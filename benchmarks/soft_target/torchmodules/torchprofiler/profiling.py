# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.
# Modified for TSPipe by Eunjin Lee

import torch
import torch.nn as nn
import os
import time
import sys
from collections import OrderedDict

class Profiling(object):
    def __init__(self, model, module_whitelist):
        if isinstance(model, torch.nn.Module) is False:
            raise Exception("Not a valid model, please provide a 'nn.Module' instance.")

        self.model = model
        self.module_whitelist = module_whitelist
        self.profiling_on = True
        self.hook_done = False
        self.unhook_done = False

        self.forward_dict = OrderedDict()
        self.backward_dict = OrderedDict()
        self.handles = []
        
        self.child_to_parent_dict = OrderedDict()
        self.accumulated_activation_size = OrderedDict() # Parent module: accumulated activation size, key: parent_id

    def __enter__(self):
        self.start()
        return self

    def __exit__(self, *args):
        self.stop()

    def processed_times(self):
        records = []
        for index, (module, forward_info) in enumerate(self.forward_dict.items()):
            module_name = str(module)
            forward_pid, forward_start, forward_stop, input_act_shape, output_act_shape, nb_params \
                                                                    = forward_info
            forward_duration = forward_stop - forward_start
            accum_activation_size = self.accumulated_activation_size[str(index)]
            
            if module in self.backward_dict:
                backward_pid, backward_start, backward_stop = self.backward_dict[module]
                backward_duration = (backward_stop - backward_start) if backward_start and backward_stop else None
                records.append((
                    module_name,
                    forward_start * 1e6,                                                # Convert to microseconds
                    forward_duration * 1e6,                                             # Convert to microseconds
                    forward_pid,
                    backward_start * 1e6 if backward_start is not None else -1,      
                    backward_duration * 1e6 if backward_duration is not None else -1,
                    backward_pid,
                    input_act_shape,
                    output_act_shape,
                    nb_params,
                    accum_activation_size  # Convert to bytes
                ))
            else:
                records.append((
                    module_name,
                    forward_start * 1e6,                                             
                    forward_duration * 1e6,                                          
                    forward_pid,
                    -1,
                    -1,
                    -1,
                    input_act_shape,
                    output_act_shape,
                    nb_params,
                    accum_activation_size
                ))

        return records
    
    def start(self):
        if self.hook_done is False:
            self.hook_done = True
            self.register_hooks(self.model)
        self.profiling_on = True
        return self

    def stop(self):
        self.profiling_on = False
        if self.unhook_done is False:
            self.unhook_done = True
            self.unhook_modules(self.model)
        return self
        
    def reset_hooks(self) -> None:
        for h in self.handles:
            h.remove()
        self.handles.clear()
        
    # =============================
    # Forward and Backward hooks    
    # =============================
    def _forward_pre_hook(self, module, input):
        start_time = time.time()
        if self.profiling_on:
            self.forward_dict[module] = [os.getpid(), start_time]
            
    def _forward_hook(self, module, input, output):
        if not self.profiling_on or module not in self.forward_dict:
            return
        torch.cuda.synchronize()
        stop_time = time.time()
        pid, start_time = self.forward_dict[module][:2]
        

        input_shape = list(input[0].size()) if isinstance(input, tuple) and len(input) > 0 else None
        output_shape = list(output.size()) if isinstance(output, torch.Tensor) else \
                    list(output[0].size()) if isinstance(output, (list, tuple)) and output else None
        nb_params = sum(p.numel() for p in module.parameters() if p.requires_grad)
        
        self.forward_dict[module] = [pid, start_time, stop_time, input_shape, output_shape, nb_params]


    def _backward_pre_hook(self, module, grad_output):
        start_time = time.time() # s
        if not self.profiling_on:
            return grad_output
        self.backward_dict[module] = [os.getpid(), start_time]
        return tuple(g.clone() for g in grad_output)

    def _backward_hook(self, module, grad_input, grad_output):
        if not self.profiling_on:
            return grad_input
        
        torch.cuda.synchronize()
        stop_time = time.time() # s
        if module in self.backward_dict:
            pid, start_time = self.backward_dict[module][:2]
            self.backward_dict[module] = [pid, start_time, stop_time]
            
        return tuple(g.clone() if g is not None else None for g in grad_input)

    def _forward_hook_deep_wrapper(self, parent_id):
        def forward_hook_deep(module, input, output):
            if isinstance(output, torch.Tensor):
                act_size_bytes = output.numel() * output.element_size()
            elif isinstance(output, (list, tuple)):
                act_size_bytes = sum(o.numel() * o.element_size() for o in output if isinstance(o, torch.Tensor))
            else:
                act_size_bytes = 0

            self.accumulated_activation_size.setdefault(parent_id, 0)
            self.accumulated_activation_size[parent_id] += act_size_bytes
        return forward_hook_deep

    def register_deep_hooks(self, parent_id, module):
        if len(list(module.children())) == 0: # register only leaf modules
            h5 = module.register_forward_hook(self._forward_hook_deep_wrapper(parent_id))
            self.handles.append(h5)
        else:
            for child_name, child_module in module.named_children():
                self.register_deep_hooks(parent_id, child_module)

    def register_hooks(self, model):
        self.reset_hooks()
        for name, module in model.named_children():              
            """
                We assume the model is already in a nn.Sequential format.
                See line 206 in /benchmarks/soft_target/train_kd.py in TSPipe
            """
            handle1 = module.register_forward_pre_hook(self._forward_pre_hook)
            handle2 = module.register_forward_hook(self._forward_hook)
            handle3 = module.register_full_backward_pre_hook(self._backward_pre_hook)
            handle4 = module.register_full_backward_hook(self._backward_hook)
            self.handles.extend([handle1, handle2, handle3, handle4])

            # Register deep hooks for accumulated activation size.
            self.register_deep_hooks(name, module)
            
    def unhook_modules(self, module):
        child_modules = module.__dict__['_modules']

        for name, sub_module in child_modules.items():
            # nn.Module is the only thing we care about.
            if sub_module is None or not isinstance(sub_module, torch.nn.Module):
                break

            sub_module_name = sub_module.__class__.__name__
            sub_sub_modules = sub_module.__dict__['_modules']
            if len(sub_sub_modules) > 0 and sub_module_name not in self.module_whitelist:
                # Recursively visit this module's descendants.
                self.unhook_modules(sub_module)
            else:
                self.reset_hooks()
