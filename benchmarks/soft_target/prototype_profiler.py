# This is a profiling utility that generates a layer-level graph (DAG) of a given model 
# to be used by a partitioning optimizer.

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.backends.cudnn as cudnn
import torchvision.transforms as transforms
import torchmodules.torchsummary as torchsummary
import torchmodules.torchprofiler as torchprofiler
import os
import time
import sys

from functools import partial
from collections import OrderedDict

import dataset.datasets as small_datasets
from models.factory import create_model
from utils import load_pretrained_model
from kd_losses import SoftTarget
from tspipe.batch_ops import defaultScatterGatherFn
from prototype_utils import get_named_blocks, get_flattened_vit, get_flattened_teacher_layers

tnet = create_model('vit_large', num_class=100, image_size=224)
checkpoint = torch.load('./results/base/base-i100-vit-large/model_best.pth.tar', 'cpu')
load_pretrained_model(tnet, checkpoint['net'])
tnet.cuda()

snet = create_model('resnet152', num_class=100, image_size=224)
checkpoint = torch.load('./results/base/base-i100-resnet152/initial_r152.pth.tar', 'cpu')
load_pretrained_model(snet, checkpoint['net'])
snet.cuda()


# criterion = (SoftTarget(T=4.0), torch.nn.CrossEntropyLoss().cuda())
optimizer = torch.optim.SGD(snet.parameters(), lr=0.1,
                            momentum=0.9,
                            weight_decay=1e-4,
                            nesterov=True)

# print(snet)
cudnn.benchmark = True

dataset = small_datasets.ImageNet100
mean = (0.485, 0.456, 0.406)
std = (0.229, 0.224, 0.225)
train_dataset = partial(dataset, split='train')

train_transform = transforms.Compose([
        transforms.Pad(4, padding_mode='reflect'),
        transforms.RandomResizedCrop(224, scale=(0.08, 1.)),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(mean=mean, std=std)
    ])
train_loader = torch.utils.data.DataLoader(
    train_dataset(root='/nas-ssd/datasets/imagenet2012/imagenet', transform=train_transform),
    batch_size=16, shuffle=True, num_workers=24, pin_memory=True)


class AverageMeter(object):
    """Computes and stores the average and current value"""
    def __init__(self):
        self.reset()

    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0

    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count

def kd_loss(student_logits, teacher_logits, labels, alpha=0.5, temperature=4.0):
    kd = F.kl_div(
        F.log_softmax(student_logits / temperature, dim=1),
        F.softmax(teacher_logits / temperature, dim=1),
        reduction='batchmean'
    ) * (temperature ** 2)
    ce = F.cross_entropy(student_logits, labels)
    return alpha * kd + (1 - alpha) * ce

IS_VERBOSE = True # FIXME

def profile_train(train_loader, tnet, snet, optimizer, profile_target, microbatch_chunks=4):
    batch_time_meter = AverageMeter()
    data_time_meter = AverageMeter()
    NUM_STEPS_TO_PROFILE = 3  # profile 100 steps or minibatches
    profile_target_model = tnet if profile_target == 'tnet' else snet

    # switch to train mode
    tnet.eval()
    snet.train()

    layer_timestamps = []
    data_times = []

    iteration_timestamps = []
    opt_step_timestamps = []
    data_timestamps = []

    start_time = time.time()
    for step, minibatches in enumerate(train_loader):
        data_pid = os.getpid()
        data_time = time.time() - start_time
        data_time_meter.update(data_time)

        with torchprofiler.Profiling(profile_target_model, module_whitelist=[]) as batch_p:
            microbatches = defaultScatterGatherFn.scatter(minibatches, chunks=microbatch_chunks)

            optimizer.zero_grad()
            accumulated_loss = 0.0

            for micro_x, micro_y in microbatches:
                micro_x,micro_y = micro_x.cuda(), micro_y.cuda()

                with torch.no_grad():
                    t_logits = tnet(micro_x).detach()
                
                s_logits = snet(micro_x)  # shape: [B, C]
                assert t_logits.shape == s_logits.shape

                loss = kd_loss(s_logits, t_logits, micro_y)
                loss.backward()
                accumulated_loss += loss.item()
                print(f"[Step {step}] Loss: {loss.item():.4f}")
                
            torch.nn.utils.clip_grad_norm_(snet.parameters(), max_norm=1.0)
            optimizer_step_start = time.time()
            optimizer.step()

            end_time = time.time()
            iteration_time = end_time - start_time
            batch_time_meter.update(iteration_time)
            print(f"[Step {step}] Avg microbatch loss: {accumulated_loss / microbatch_chunks:.4f}")
            
            if step > NUM_STEPS_TO_PROFILE:
                break

        layer_timestamps.append(batch_p.processed_times())
        data_times.append(data_time)

        # if IS_VERBOSE:
        #     print('End-to-end time: {batch_time.val:.3f} s ({batch_time.avg:.3f} s)'.format(
        #             batch_time=batch_time_meter))

        iteration_timestamps.append({"start": start_time * 1000 * 1000,
                                        "duration": iteration_time * 1000 * 1000})
        opt_step_timestamps.append({"start": optimizer_step_start * 1000 * 1000,
                                    "duration": (end_time - optimizer_step_start) * 1000 * 1000, "pid": os.getpid()})
        data_timestamps.append({"start":  start_time * 1000 * 1000,
                                "duration": data_time * 1000 * 1000, "pid": data_pid})
        start_time = time.time()
        print(f"[Step {step}] Data time: {data_time:.4f} s, Batch time: {iteration_time:.4f} s, Optimizer step time: {(end_time - optimizer_step_start):.4f} s")
        
    layer_times = []
    total_accounted_time = 0.0
    if IS_VERBOSE:
        print("\n==========================================================")
        print("Layer Type    Forward Time (ms)    Backward Time (ms)")
        print("==========================================================")

    for i in range(len(layer_timestamps[0])):
        layer_type = str(layer_timestamps[0][i][0])
        layer_forward_time_sum = 0.0
        layer_backward_time_sum = 0.0

        for j in range(len(layer_timestamps)):
            layer_forward_time_sum += (layer_timestamps[j][i][2] / 1000)
            layer_backward_time_sum += (layer_timestamps[j][i][5] / 1000)
        layer_times.append((layer_type, layer_forward_time_sum / len(layer_timestamps),
                                    layer_backward_time_sum / len(layer_timestamps)))
        if IS_VERBOSE:
            print(layer_times[-1][0], layer_times[-1][1], layer_times[-1][2])
        total_accounted_time += (layer_times[-1][1] + layer_times[-1][2])
    
    print("Total accounted time: %.3f ms" % total_accounted_time)
    return layer_times, (sum(data_times) * 1000.0) / len(data_times)

print("Collecting profile...")
for i, (model_input, _) in enumerate(train_loader):
    model_input = model_input.cuda()
    # print(get_named_blocks(tnet))
    # sys.exit(0)
    if i > 0:
        break
    t_summary = torchsummary.summary(model=tnet, module_whitelist=[], model_input=(model_input,),
                                       verbose=False, device="cuda")
    s_summary = torchsummary.summary(model=snet, module_whitelist=[], model_input=(model_input,),
                                       verbose=False, device="cuda")
    
    t_per_layer_times, t_data_time = profile_train(train_loader, tnet, snet, 
                                                    optimizer, profile_target='tnet')
    s_per_layer_times, s_data_time = profile_train(train_loader, tnet, snet,
                                                    optimizer, profile_target='snet')




# $ export CUDA_VISIBLE_DEVICES=4,5,6,7
# $ python train_kd.py \
#          --img_root=/nas-ssd/datasets/imagenet2012/imagenet --save_root=./results/st/ \
#          --t_model=./results/base/base-i100-vit-large/model_best.pth.tar \
#          --s_init=./results/base/base-i100-resnet152/initial_r152.pth.tar \
# 			   --kd_mode=st --lambda_kd=0.1 --t_name=vit_large --s_name=resnet152 \
# 			   --T=4.0 --data_name=imagenet100 --num_class=100 --batch_size=16 \
# 			   --tspipe-enable --tspipe-config=tspipe.yaml --num-node=1 --rank=0 --ip=localhost \
# 			   --note=kd-run
