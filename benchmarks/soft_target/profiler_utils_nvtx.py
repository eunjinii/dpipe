# Previous profiler_utils.py
import torch
import torch.nn as nn
import torch.cuda.nvtx as nvtx

# Teacher / Student 추가 
def create_nvtx_profile_hooks(model_type='student'):
    
    def forward_pre_hook(module_name):
        def hook(module, input):
            nvtx.range_push(f"{model_type}_forward_{module_name}_{module.__class__.__name__}_{id(module)}")
        return hook

    def forward_hook(module_name):
        def hook(module, input, output):
            nvtx.range_pop()
        return hook
        
    def backward_pre_hook(module_name):
        def hook(module, grad_output):
            nvtx.range_push(f"{model_type}_backward_{module_name}_{module.__class__.__name__}_{id(module)}")
            return grad_output
            # return None
        return hook

    def backward_hook(module_name):
        def hook(module, grad_input, grad_output):
            nvtx.range_pop()
            return grad_input
            # return None
        return hook
    return forward_pre_hook, forward_hook, backward_pre_hook, backward_hook

# def register_detailed_hooks(model):
def register_detailed_hooks(model, model_type='student'):
    """Register detailed profiling hooks for DeiT model
    Args:
        model: The model to register hooks on
        model_type: Either 'student' or 'teacher' to distinguish in profiling
    """
    forward_pre_hook, forward_hook, backward_pre_hook, backward_hook = create_nvtx_profile_hooks(model_type)

    # Transformer specific layers
    for name, module in model.named_modules():
        # Patch Embedding
        if "patch_embed" in name:
            module.register_forward_pre_hook(forward_pre_hook("patch_embed"))
            module.register_forward_hook(forward_hook("patch_embed"))
            module.register_full_backward_pre_hook(backward_pre_hook("patch_embed"))
            module.register_full_backward_hook(backward_hook("patch_embed"))

        # Attention components
        elif "attn" in name:
            if "qkv" in name:
                module.register_forward_pre_hook(forward_pre_hook("qkv_transform"))
                module.register_forward_hook(forward_hook("qkv_transform"))
                module.register_full_backward_pre_hook(backward_pre_hook("qkv_transform"))
                module.register_full_backward_hook(backward_hook("qkv_transform"))
            elif "proj" in name:
                module.register_forward_pre_hook(forward_pre_hook("attention_proj"))
                module.register_forward_hook(forward_hook("attention_proj"))
                module.register_full_backward_pre_hook(backward_pre_hook("attention_proj"))
                module.register_full_backward_hook(backward_hook("attention_proj"))
            else:
                module.register_forward_pre_hook(forward_pre_hook("attention"))
                module.register_forward_hook(forward_hook("attention"))
                module.register_full_backward_pre_hook(backward_pre_hook("attention"))
                module.register_full_backward_hook(backward_hook("attention"))

        # MLP blocks
        elif "mlp" in name:
            if isinstance(module, nn.Linear):
                module.register_forward_pre_hook(forward_pre_hook("mlp_linear"))
                module.register_forward_hook(forward_hook("mlp_linear"))
                module.register_full_backward_pre_hook(backward_pre_hook("mlp_linear"))
                module.register_full_backward_hook(backward_hook("mlp_linear"))
            elif isinstance(module, nn.GELU):
                module.register_forward_pre_hook(forward_pre_hook("mlp_gelu"))
                module.register_forward_hook(forward_hook("mlp_gelu"))
                module.register_full_backward_pre_hook(backward_pre_hook("mlp_gelu"))
                module.register_full_backward_hook(backward_hook("mlp_gelu"))

        # Layer Norm
        elif isinstance(module, nn.LayerNorm):
            module.register_forward_pre_hook(forward_pre_hook("layernorm"))
            module.register_forward_hook(forward_hook("layernorm"))
            module.register_full_backward_pre_hook(backward_pre_hook("layernorm"))
            module.register_full_backward_hook(backward_hook("layernorm"))

# timm 라이브러리 기반 
def register_detailed_hooks_for_regnet(model, model_type='teacher'):
    """
    RegNetY 등 Conv 기반 모델용으로,
    Conv2d / BatchNorm2d / ReLU / Linear / AdaptiveAvgPool2d 등에 훅 등록 예시
    """
    forward_pre_hook, forward_hook, backward_pre_hook, backward_hook = create_nvtx_profile_hooks(model_type)

    for name, module in model.named_modules():
        # Conv2d
        if isinstance(module, nn.Conv2d):
            module.register_forward_pre_hook(forward_pre_hook(f"conv2d_{name}"))
            module.register_forward_hook(forward_hook(f"conv2d_{name}"))
            module.register_full_backward_pre_hook(backward_pre_hook(f"conv2d_{name}"))
            module.register_full_backward_hook(backward_hook(f"conv2d_{name}"))

        # BatchNorm2d
        elif isinstance(module, nn.BatchNorm2d):
            module.register_forward_pre_hook(forward_pre_hook(f"bn2d_{name}"))
            module.register_forward_hook(forward_hook(f"bn2d_{name}"))
            module.register_full_backward_pre_hook(backward_pre_hook(f"bn2d_{name}"))
            module.register_full_backward_hook(backward_hook(f"bn2d_{name}"))

        # ReLU (또는 nn.SiLU, nn.Hardswish 등등 Activation)
        elif isinstance(module, nn.ReLU):
            module.register_forward_pre_hook(forward_pre_hook(f"relu_{name}"))
            module.register_forward_hook(forward_hook(f"relu_{name}"))
            module.register_full_backward_pre_hook(backward_pre_hook(f"relu_{name}"))
            module.register_full_backward_hook(backward_hook(f"relu_{name}"))

        # Adaptive Pool (Global Pool)
        elif isinstance(module, nn.AdaptiveAvgPool2d):
            module.register_forward_pre_hook(forward_pre_hook(f"gap_{name}"))
            module.register_forward_hook(forward_hook(f"gap_{name}"))
            module.register_full_backward_pre_hook(backward_pre_hook(f"gap_{name}"))
            module.register_full_backward_hook(backward_hook(f"gap_{name}"))

        # Linear (FC layer)
        elif isinstance(module, nn.Linear):
            module.register_forward_pre_hook(forward_pre_hook(f"linear_{name}"))
            module.register_forward_hook(forward_hook(f"linear_{name}"))
            module.register_full_backward_pre_hook(backward_pre_hook(f"linear_{name}"))
            module.register_full_backward_hook(backward_hook(f"linear_{name}"))

    print(f"[INFO] RegNet hooks registered for {model_type} model!")