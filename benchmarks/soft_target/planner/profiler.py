# This is a profiling utility that generates a layer-level graph (DAG) of a given model 
# to be used by a partitioning optimizer.

import os
import time
import sys
sys.path.append("..")
import csv

import torch
import torch.nn.functional as F
import torch.backends.cudnn as cudnn
import torchvision.transforms as transforms
import torchmodules.torchprofiler as torchprofiler
import numpy as np
from functools import partial

import dataset.datasets as small_datasets
from models.factory import create_model
from utils import load_pretrained_model
from tspipe.batch_ops import defaultScatterGatherFn

tnet = create_model('vit_large', num_class=100, image_size=224)
checkpoint = torch.load('../results/base/base-i100-vit-large/model_best.pth.tar', 'cpu')
load_pretrained_model(tnet, checkpoint['net'])
if not isinstance(tnet, torch.nn.Sequential):
    tnet = tnet.to_sequential()
tnet.cuda()

# print("Teacher model loaded: %s" % tnet)
    
snet = create_model('resnet152', num_class=100, image_size=224)
checkpoint = torch.load('../results/base/base-i100-resnet152/initial_r152.pth.tar', 'cpu')
load_pretrained_model(snet, checkpoint['net'])
if not isinstance(snet, torch.nn.Sequential):
    snet = snet.to_sequential()
snet.cuda()

optimizer = torch.optim.SGD(snet.parameters(), lr=0.1,
                            momentum=0.9,
                            weight_decay=1e-4,
                            nesterov=True)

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

NUM_EPOCHS = 1 
IS_VERBOSE = True # FIXME
NUM_MICROBATCHES = 4
NUM_STEPS_TO_PROFILE = 1  # profile 100 steps or minibatches
TARGET_MICROBATCH_START = 2 # < NUM_STEPS_TO_PROFILE * NUM_MICROBATCHES, microbatch chunks to profile
TARGET_MICROBATCH_END = 2 # < NUM_STEPS_TO_PROFILE * NUM_MICROBATCHES, microbatch chunks to profile

def profile_train(train_loader, tnet, snet, optimizer, profile_target, microbatch_chunks=4):
    mini_times_meter = AverageMeter()
    micro_times_meter = AverageMeter()

    profile_target_model = tnet if profile_target == 'tnet' else snet
    tnet.eval()
    snet.train()

    microbatch_profiles = []
    
    for step, minibatches in enumerate(train_loader):
        mini_start_time = time.time()
        microbatches = defaultScatterGatherFn.scatter(minibatches, chunks=microbatch_chunks)
        optimizer.zero_grad()
        accumulated_loss = 0.0 # for logging

        for ustep, (micro_x, micro_y) in enumerate(microbatches):
            micro_start_time = time.time()
            micro_x, micro_y = micro_x.cuda(), micro_y.cuda()

            with torchprofiler.Profiling(profile_target_model, module_whitelist=[]) as micro_p:
                with torch.no_grad():
                    t_logits = tnet(micro_x)
                s_logits = snet(micro_x)  # shape: [B, C]                
                loss = kd_loss(s_logits, t_logits, micro_y) / microbatch_chunks
                loss.backward() # Backward pass, gradients are accumulated in .grad buffers
                accumulated_loss += loss.item() # for logging

            micro_time = time.time() - micro_start_time
            micro_times_meter.update(micro_time) # Not used in the final output, but useful for debugging
            microbatch_profiles.append(micro_p.processed_times())

        torch.nn.utils.clip_grad_norm_(snet.parameters(), max_norm=1.0)
        optimizer.step()

        mini_time = time.time() - mini_start_time
        mini_times_meter.update(mini_time)
        print(f"[Step {step}] Avg microbatch loss: {accumulated_loss / microbatch_chunks:.4f}")

        if step > NUM_STEPS_TO_PROFILE:
            break

    num_micro_steps = len(microbatch_profiles)
    num_layers = len(microbatch_profiles[0])
    layer_profile = []
    total_accounted_time = 0.0
    
    print(f"Total steps profiled: {num_micro_steps}, Total layers: {num_layers}")
    
    target_microbatch = microbatch_profiles[TARGET_MICROBATCH_START]
    for i in range(num_layers):
        total_forward_time = sum(step[i][2] for step in microbatch_profiles) / 1000  # µs → ms
        total_backward_time = sum(step[i][5] for step in microbatch_profiles if step[i][5] >= 0) / 1000  # only valid entries
        input_shape = target_microbatch[i][7] # [4, 1024, 14, 14] 
        output_shape = target_microbatch[i][8] # [4, 1024, 14, 14] 
        parameter_size = target_microbatch[i][9] * 4
        layer_activation_size = target_microbatch[i][10] * 4  # in bytes, assuming float32 (4 bytes)

        avg_forward_time = total_forward_time / num_micro_steps
        avg_backward_time = total_backward_time / num_micro_steps
        total_accounted_time += avg_forward_time + avg_backward_time
        output_activation_size = int(np.prod(output_shape)) * 4 if output_shape is not None else 0

        profiles = {
            'layer': f'layer{i}',
            'forward_time': avg_forward_time,
            'backward_time': avg_backward_time,
            'parameter_size': parameter_size,
            'output_activation_size': output_activation_size,
            'layer_activation_size': layer_activation_size,
        }
        layer_profile.append(profiles)

    OUTPUT_DIR = './profile'
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    OUTPUT_PATH = os.path.join(OUTPUT_DIR, f"{profile_target}.csv")
    
    with open(OUTPUT_PATH, mode='w', newline='') as csvfile:
        writer = csv.DictWriter(csvfile, fieldnames=layer_profile[0].keys())
        writer.writeheader()
        writer.writerows(layer_profile)
        
    print("Total accounted time: %.3f ms" % total_accounted_time)
    return layer_profile, micro_times_meter


# if __name__ == '__main__':
print("Collecting profile...")
t_layer_profile, t_micro_times_meter = profile_train(train_loader, tnet, snet, optimizer, profile_target='tnet')
s_layer_profile, s_micro_times_meter = profile_train(train_loader, tnet, snet, optimizer, profile_target='snet')

if IS_VERBOSE:
    print("\nTEACHER MODEL ======================================================================================================")
    print("Layer    Forward Time (ms)    Backward Time (ms)    Output Act Size (B)    Layer Param Size (B)   Layer Act Size (B)")
    print("====================================================================================================================")
    for i, layer in enumerate(t_layer_profile):
        print(f"{layer['layer']:>7} {layer['forward_time']:>20.3f} {layer['backward_time']:>20.3f} "
              f"{layer['output_activation_size']:>20} {layer['parameter_size']:>20} {layer['layer_activation_size']:>20}")

    print("\nSTUDENT MODEL ======================================================================================================")
    print("Layer    Forward Time (ms)    Backward Time (ms)    Output Act Size (B)    Layer Param Size (B)   Layer Act Size (B)")
    print("====================================================================================================================")
    for i, layer in enumerate(s_layer_profile):
        print(f"{layer['layer']:>7} {layer['forward_time']:>20.3f} {layer['backward_time']:>20.3f} "
              f"{layer['output_activation_size']:>20} {layer['parameter_size']:>20} {layer['layer_activation_size']:>20}")

