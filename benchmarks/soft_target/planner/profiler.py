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

# print("Student model loaded: %s" % snet)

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
    batch_size=64, shuffle=True, num_workers=24, pin_memory=True)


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
NUM_MICROBATCHES = 1
NUM_STEPS_TO_PROFILE = 10  # profile 100 steps or minibatches
TARGET_MICROBATCH_START = 10 # < NUM_STEPS_TO_PROFILE * NUM_MICROBATCHES, microbatch chunks to profile

def profile_train(train_loader, tnet, snet, optimizer, profile_target, microbatch_chunks=NUM_MICROBATCHES):
    mini_times_meter = AverageMeter()
    # micro_times_meter = AverageMeter()

    profile_target_model = tnet if profile_target == 'tnet' else snet
    tnet.eval()
    snet.train()

    microbatch_profiles = []

    for step, minibatches in enumerate(train_loader):
        microbatches = defaultScatterGatherFn.scatter(minibatches, chunks=microbatch_chunks)
        
        mini_start_time = time.time()
        optimizer.zero_grad()
        accumulated_loss = 0.0 # for logging

        for ustep, (micro_x, micro_y) in enumerate(microbatches):
            micro_x, micro_y = micro_x.cuda(), micro_y.cuda()

            with torchprofiler.Profiling(profile_target_model, module_whitelist=[]) as micro_profiler:
                with torch.no_grad():
                    t_logits = tnet(micro_x)
                s_logits = snet(micro_x)  # shape: [B, C]                
                loss = kd_loss(s_logits, t_logits, micro_y) / microbatch_chunks
                loss.backward() # Backward pass, gradients are accumulated in .grad buffers
                accumulated_loss += loss.item() # for logging

            microbatch_profiles.append(micro_profiler.processed_times())

        torch.nn.utils.clip_grad_norm_(snet.parameters(), max_norm=1.0)
        optimizer.step()

        mini_time = time.time() - mini_start_time
        mini_times_meter.update(mini_time*1000)
        print(f"[Step {step}] loss: {accumulated_loss:.4f}")

        if step > NUM_STEPS_TO_PROFILE:
            break

    print(f"[Info] Average mini-batch time: {mini_times_meter.avg:.3f} ms")

    num_micro_steps = len(microbatch_profiles)
    num_layers = len(microbatch_profiles[0])
    layer_profile = []
    
    print(f"========== Total steps profiled: {num_micro_steps}, Total layers: {num_layers} ==========")
    
    target_microbatches = microbatch_profiles[TARGET_MICROBATCH_START:TARGET_MICROBATCH_START+10]    

    for layer_idx in range(num_layers):
        fwd_times = []
        bwd_times = []
        input_sizes = []
        output_sizes = []
        interm_sizes = []
        param_sizes = []

        for step in target_microbatches:
            layer_record = step[layer_idx]
            forward_time_ms = layer_record[1] # Convert to ms
            backward_time_ms = layer_record[3] if layer_record[3] >= 0 else 0  # Convert to ms, handle invalid entries
            input_shape = layer_record[5]  # e.g., [4, 1024, 14, 14]
            output_shape = layer_record[6]  # e.g., [4, 1024, 14, 14]
            input_activation_size_kb = int(np.prod(input_shape)) * 4 / 1024 if input_shape is not None else 0 # assuming float32 (4 bytes) and convert to KB
            output_activation_size_kb = int(np.prod(output_shape)) * 4 / 1024 if output_shape is not None else 0 # assuming float32 (4 bytes) and convert to KB
            accum_activation_size_kb = layer_record[8] / 1024 # already in bytes
            parameter_size_kb = layer_record[7] * 4 / 1024  # assuming float32 (4 bytes) and convert to KB
            
            fwd_times.append(forward_time_ms)
            bwd_times.append(backward_time_ms)
            input_sizes.append(input_activation_size_kb)
            output_sizes.append(output_activation_size_kb)
            interm_sizes.append(accum_activation_size_kb)
            param_sizes.append(parameter_size_kb)

        profiles = {
            'layer': f'layer{layer_idx}',
            'forward_time_ms': np.mean(fwd_times),
            'backward_time_ms': np.mean(bwd_times),
            'input_activation_size_kb': np.mean(input_sizes),
            'output_activation_size_kb': np.mean(output_sizes),
            'accum_activation_size_kb': np.mean(interm_sizes),
            'parameter_size_kb': np.mean(param_sizes),
        }
        layer_profile.append(profiles)

    OUTPUT_DIR = './profile'
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    OUTPUT_PATH = os.path.join(OUTPUT_DIR, f"{profile_target}.csv")
    
    if not layer_profile:
        print("[Warning] layer_profile is empty. No file written.")
        return

    try:
        with open(OUTPUT_PATH, mode='w', newline='') as csvfile:
            writer = csv.DictWriter(csvfile, fieldnames=layer_profile[0].keys())
            writer.writeheader()
            writer.writerows(layer_profile)
        print(f"[Info] Profile written to {OUTPUT_PATH}")
    except Exception as e:
        print(f"[Error] Failed to write profile CSV: {e}")

    return layer_profile


print("Collecting profile...")
t_layer_profile = profile_train(train_loader, tnet, snet, optimizer, profile_target='tnet')
s_layer_profile = profile_train(train_loader, tnet, snet, optimizer, profile_target='snet')

if IS_VERBOSE:
    print("\nTEACHER MODEL ========================================================================================================")
    print("Layer    Forward Time (ms)    Backward Time (ms)    Output Act Size (KB)   Interm Act Size (KB)   Layer Param Size (KB)")
    print("======================================================================================================================")
    for i, layer in enumerate(t_layer_profile):
        print(f"{layer['layer']:>7} {layer['forward_time_ms']:>20.3f} {layer['backward_time_ms']:>20.3f} "
              f"{layer['output_activation_size_kb']:>20} {layer['accum_activation_size_kb']:>20} {layer['parameter_size_kb']:>20} ")

    print("\nSTUDENT MODEL ========================================================================================================")
    print("Layer    Forward Time (ms)    Backward Time (ms)    Output Act Size (KB)   Interm Act Size (KB)   Layer Param Size (KB)")
    print("======================================================================================================================")
    for i, layer in enumerate(s_layer_profile):
        print(f"{layer['layer']:>7} {layer['forward_time_ms']:>20.3f} {layer['backward_time_ms']:>20.3f} "
              f"{layer['output_activation_size_kb']:>20} {layer['accum_activation_size_kb']:>20} {layer['parameter_size_kb']:>20} ")

