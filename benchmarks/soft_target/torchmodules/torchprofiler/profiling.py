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
        # self.forward_original_methods = {}
        self.hook_done = False
        self.unhook_done = False

        # self.record = {'forward':[], 'backward': []}
        self.forward_dict = OrderedDict()
        self.backward_dict = OrderedDict()
        self.forward_stack = []
        # self.backward_stack = []
        self.handles = []
        
        # self.shape_record = {}

    def __enter__(self):
        self.start()
        return self

    def __exit__(self, *args):
        self.stop()

    # def __str__(self):
    #     tot_time = 0.0

    #     ret = ""
    #     ret += "\n===============================================================\n"
    #     ret += "Forward Times\n"
    #     ret += "===============================================================\n"
    #     for i in range(len(self.record['forward'])):
    #         record_item = self.record['forward'][i]
    #         ret += "layer{:3d}:\t{:.6f} ms\t({})\n".format(
    #             i + 1, (record_item[3] - record_item[1]) * 1000, record_item[0])
    #         tot_time += ((record_item[3] - record_item[1]) * 1000)

    #     ret += "\n===============================================================\n"
    #     ret += "Backward Times\n"
    #     ret += "===============================================================\n"
    #     self.record['backward'].reverse()
    #     for i in range(len(self.record['forward'])):
    #         try:
    #             record_item = self.record['backward'][i]
    #             ret += "layer{:3d}:\t{:.6f} ms\t({})\n".format(
    #                 i + 1, (record_item[3] - record_item[1]) * 1000, record_item[0])
    #             tot_time += ((record_item[3] - record_item[1]) * 1000)
    #         except Exception as e:
    #             # Oops, this layer doesn't have metadata as needed.
    #             pass

    #     ret += ("\nTotal accounted time in forward and backward pass: %.6f ms" % tot_time)
    #     return ret
    
    def processed_times(self):
        records = []
        for module, forward_info in self.forward_dict.items():
            forward_pid, forward_start, forward_stop, input_act_shape, output_act_shape, nb_params \
                                                                    = forward_info
            forward_duration = forward_stop - forward_start
            
            if module in self.backward_dict:
                backward_pid, backward_start, backward_stop = self.backward_dict[module]
                backward_duration = (backward_stop - backward_start) * 1e6 if backward_start and backward_stop else None
                records.append((
                    module,
                    forward_start * 1e6,                                                # Convert to microseconds
                    forward_duration * 1e6,                                             # Convert to microseconds
                    forward_pid,
                    backward_start * 1e6 if backward_start is not None else -1,      
                    backward_duration * 1e6 if backward_duration is not None else -1,
                    backward_pid,
                    input_act_shape,
                    output_act_shape,
                    nb_params
                ))
            else:
                records.append((
                    module,
                    forward_start * 1e6,                                             
                    forward_duration * 1e6,                                          
                    forward_pid,
                    -1,
                    -1,
                    -1,
                    input_act_shape,
                    output_act_shape,
                    nb_params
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

    # def tensor_size_in_bytes(self, shape, dtype=torch.float32):
    #     return int(torch.prod(torch.tensor(shape))) * torch.tensor([], dtype=dtype).element_size()
    
    def register_hooks(self, model):
        """
        [NEW!] Register hooks to the model for profiling.
        """
        def forward_pre_hook(module, input):
            start_time = time.time()
            if self.profiling_on:
                # self.forward_stack.append((module, start_time, os.getpid()))
                self.forward_dict[module] = [os.getpid(), start_time]
        
        def forward_hook(module, input, output):
            if not self.profiling_on or module not in self.forward_dict:
                return
            torch.cuda.synchronize()
            stop_time = time.time()
            pid, start_time = self.forward_dict[module][:2]
            
            if isinstance(input, tuple) and len(input) > 0:
                input_act_shape = list(input[0].size())
            else:
                input_act_shape = None
            if isinstance(output, torch.Tensor):
                output_act_shape = list(output.size())
            elif isinstance(output, tuple) and len(output) > 0:
                output_act_shape = list(output[0].size())
            else:
                output_act_shape = None
                
            nb_params = sum(p.numel() for p in module.parameters() if p.requires_grad)
            self.forward_dict[module] = [pid, start_time, stop_time, input_act_shape, output_act_shape, nb_params]
            
        def backward_pre_hook(module, grad_output):
            start_time = time.time() # s
            if not self.profiling_on:
                return grad_output
            self.backward_dict[module] = [os.getpid(), start_time]
            return tuple(g.clone() for g in grad_output)

        def backward_hook(module, grad_input, grad_output):
            if not self.profiling_on:
                return grad_input
            
            torch.cuda.synchronize()
            stop_time = time.time() # s

            # if isinstance(grad_output[0], torch.Tensor):
            #     grad_shape = list(grad_output[0].size())
            #     grad_size_bytes = self.tensor_size_in_bytes(grad_shape)
            # else:
            #     grad_shape = grad_size_bytes = None
            
            if module in self.backward_dict:
                pid, start_time = self.backward_dict[module][:2]
                self.backward_dict[module] = [pid, start_time, stop_time, grad_shape, grad_size_bytes]
            # else:
            #     self.backward_dict[module] = [pid, None, stop_time]
            return tuple(g.clone() if g is not None else None for g in grad_input)

        self.reset_hooks()
        for name, module in model.named_children():
            # 
            # We assume the model is already in a nn.Sequential format.
            # See line 206 in /benchmarks/soft_target/train_kd.py
            #
            handle1 = module.register_forward_pre_hook(forward_pre_hook)
            handle2 = module.register_forward_hook(forward_hook)
            handle3 = module.register_full_backward_pre_hook(backward_pre_hook)
            handle4 = module.register_full_backward_hook(backward_hook)
            self.handles.extend([handle1, handle2, handle3, handle4])

    def unhook_modules(self, module):
        sub_modules = module.__dict__['_modules']

        for name, sub_module in sub_modules.items():
            # nn.Module is the only thing we care about.
            if sub_module is None or not isinstance(sub_module, torch.nn.Module):
                break

            sub_module_name = sub_module.__class__.__name__
            sub_sub_modules = sub_module.__dict__['_modules']
            if len(sub_sub_modules) > 0 and sub_module_name not in self.module_whitelist:
                #
                # Recursively visit this module's descendants.
                #
                self.unhook_modules(sub_module)
            else:
                self.reset_hooks()
