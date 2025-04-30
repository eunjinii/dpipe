from typing import Iterable, List, cast
from collections import OrderedDict

def get_flattened_student_layers(model: nn.Module):
    layers = OrderedDict()

    # 1. Patch embedding
    layers["patch_embed"] = model.patch_embed
    layers["pos_drop"] = model.pos_drop

    # 2. Transformer blocks
    for i, block in enumerate(model.blocks):
        layers[f"block_{i}"] = block

    # 3. Norm and classification head
    layers["norm"] = model.norm
    layers["pre_logits"] = model.pre_logits
    layers["head"] = model.head

    return list(layers.items()) 

def get_flattened_teacher_layers(model: ViTForImageClassification):
    vit = model.vit
    encoder = vit.encoder

    layers = OrderedDict()
    layers["embeddings"] = vit.embeddings

    for i, block in enumerate(encoder.layer):
        layers[f"block_{i}"] = block

    layers["classifier"] = model.classifier
    return list(layers.items())

