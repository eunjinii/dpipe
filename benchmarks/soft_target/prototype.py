import os
import sys
import time
import random
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm
from torchvision.datasets import CIFAR100
from torchvision import transforms
from torch.utils.data import DataLoader
from transformers import ViTForImageClassification, ViTConfig, ViTModel, ViTImageProcessor
from datasets import load_dataset
from functools import partial
from typing import Iterable, List, cast
from collections import OrderedDict
from timm.models.vision_transformer import _cfg

from models.vits import VisionTransformerMoCo
from prototype_dataset import get_dataloaders
from prototype_utils import get_flattened_student_layers, get_flattened_teacher_layers

seed = 42
torch.manual_seed(seed)
np.random.seed(seed)
random.seed(seed)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def split(module_children: Iterable[torch.nn.Module], balance: List[int]) -> List[torch.nn.Sequential]:
    j = 0
    partitions = []
    layers: OrderedDict[str, torch.nn.Module] = OrderedDict()
    for name, layer in module_children:
        layer_input: torch.nn.Module = layer

        if len(layers) == 0:
            # make this layer as leaf
            for param in layer_input.parameters():
                param.detach_()
                param.requires_grad = True
                assert param.is_leaf
            
        layers[name] = layer_input

        if len(layers) == balance[j]:
            # Group buffered layers as a partition.
            partition = torch.nn.Sequential(layers)
            partitions.append(partition)

            # Prepare for the next partition.
            layers.clear()
            j += 1
    print([len(part) for part in partitions])
    return cast(List[torch.nn.Sequential], partitions)


# ----------------------------
# Teacher Model
# ----------------------------
teacher_model = ViTForImageClassification.from_pretrained('google/vit-base-patch16-224')
teacher_model = teacher_model.to(device)
teacher_model.eval()
flattened_teacher = get_flattened_teacher_layers(teacher_model)
partition_teacher = split(flattened_teacher, [4, 4, 4, 2])


# ----------------------------
# Student Model + Partitioning
# ----------------------------
def vit_tiny(num_classes=1000, img_size=224, **kwargs):
    model = VisionTransformerMoCo(
        patch_size=16, embed_dim=192, depth=12, num_heads=3, mlp_ratio=4, qkv_bias=True,
        norm_layer=partial(nn.LayerNorm, eps=1e-6), **kwargs)
    model.default_cfg = _cfg()
    return model

vit_tiny = vit_tiny().to(device)
student_model = get_flattened_student_layers(vit_tiny)
partition_student = split(student_model, [4, 4, 4, 5])

# ----------------------------
# Dataset
# ----------------------------
train_loader, val_loader = get_dataloaders(
    dataset_name="imagenet_subset_100k", # cifar100, cifar10, imagenet2012, imagenet_subset_100k
    root="/nas-ssd/datasets/imagenet_subset_100k",
    batch_size=128,
    num_workers=4,
    image_size=224
)

# ----------------------------
# KD Loss Function
# ----------------------------
def kd_loss(student_logits, teacher_logits, labels, alpha=0.5, temperature=4.0):
    kd = F.kl_div(
        F.log_softmax(student_logits / temperature, dim=1),
        F.softmax(teacher_logits / temperature, dim=1),
        reduction='batchmean'
    ) * (temperature ** 2)
    ce = F.cross_entropy(student_logits, labels)
    return alpha * kd + (1 - alpha) * ce

optimizer = torch.optim.AdamW(student_model.parameters(), lr=3e-4, weight_decay=0.05)

# ----------------------------
# Evaluation
# ----------------------------
def evaluate(model, dataloader):
    model.eval()
    correct, total = 0, 0
    with torch.no_grad():
        for x, y in dataloader:
            x, y = x.to(device), y.to(device)
            preds = model(x).argmax(dim=1)
            correct += (preds == y).sum().item()
            total += y.size(0)
    acc = correct / total
    print(f"[Eval] Accuracy: {acc * 100:.2f}%")
    model.train()

# ----------------------------
# Training Loop
# ----------------------------
student_model.train()
for epoch in range(5):
    epoch_loader = tqdm(train_loader, desc=f"Epoch {epoch}", unit="batch")
    for step, (x, y) in enumerate(epoch_loader):
        x, y = x.to(device), y.to(device)

        start_time = time.time()
        with torch.no_grad():
            teacher_logits = teacher_model(x).logits
            teacher_preds = teacher_logits.argmax(dim=1)
            teacher_acc = (teacher_preds == y).float().mean().item()

        student_logits = student_model(x)
        loss = kd_loss(student_logits, teacher_logits, y)

        loss.backward()
        torch.nn.utils.clip_grad_norm_(student_model.parameters(), max_norm=1.0)
        optimizer.step()
        optimizer.zero_grad()

        duration = time.time() - start_time

        if step % 50 == 0:
            student_acc = (student_logits.argmax(dim=1) == y).float().mean().item()
            print(f"[Epoch {epoch} Step {step}] Loss: {loss.item():.4f} | Student Acc: {student_acc * 100:.2f}% | Teacher Acc: {teacher_acc * 100:.2f}% | Time: {duration:.2f}s")

    evaluate(student_model, val_loader)

# ----------------------------
# Save Model
# ----------------------------
torch.save(student_model.state_dict(), "checkpoint/student_vit_imagenet_100k.pt")
print("Finished KD training on ImageNet 100k.")
