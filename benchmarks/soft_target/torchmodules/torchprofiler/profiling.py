# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

import torch
import torch.nn as nn
import os
import time
import sys

class Profiling(object):
    def __init__(self, model, module_whitelist):
        if isinstance(model, torch.nn.Module) is False:
            raise Exception("Not a valid model, please provide a 'nn.Module' instance.")

        self.model = model
        self.module_whitelist = module_whitelist
        self.record = {'forward':[], 'backward': []}
        self.profiling_on = True
        # self.forward_original_methods = {}
        self.hook_done = False
        self.unhook_done = False

        self.forward_stack = []
        self.backward_stack = []
        self.handles = []

    def __enter__(self):
        self.start()
        return self

    def __exit__(self, *args):
        self.stop()

    def __str__(self):
        tot_time = 0.0

        ret = ""
        ret += "\n===============================================================\n"
        ret += "Forward Times\n"
        ret += "===============================================================\n"
        for i in range(len(self.record['forward'])):
            record_item = self.record['forward'][i]
            ret += "layer{:3d}:\t{:.6f} ms\t({})\n".format(
                i + 1, (record_item[3] - record_item[1]) * 1000, record_item[0])
            tot_time += ((record_item[3] - record_item[1]) * 1000)

        ret += "\n===============================================================\n"
        ret += "Backward Times\n"
        ret += "===============================================================\n"
        self.record['backward'].reverse()
        for i in range(len(self.record['forward'])):
            try:
                record_item = self.record['backward'][i]
                ret += "layer{:3d}:\t{:.6f} ms\t({})\n".format(
                    i + 1, (record_item[3] - record_item[1]) * 1000, record_item[0])
                tot_time += ((record_item[3] - record_item[1]) * 1000)
            except Exception as e:
                # Oops, this layer doesn't have metadata as needed.
                pass

        ret += ("\nTotal accounted time in forward and backward pass: %.6f ms" % tot_time)
        return ret

    def processed_times(self):
        processed_times = []
        forward_i = 0
        backward_i = 0
        last_forward_i = -1
        last_backward_i = -1
        while forward_i < len(self.record['forward']) and backward_i < len(self.record['backward']):
            forward_record_item = self.record['forward'][forward_i]
            backward_record_item = self.record['backward'][backward_i]

            # Skip incomplete records
            if len(forward_record_item) < 4 or len(backward_record_item) < 4:
                forward_i += 1
                backward_i += 1
                continue

            if forward_record_item[0] != backward_record_item[0]:
                forward_i += 1
                continue
            if forward_i != (last_forward_i + 1):
                forward_i = last_forward_i
                last_backward_i = backward_i
                backward_i += 1
            else:
                last_forward_i, last_backward_i = forward_i, backward_i
                forward_i += 1
                backward_i += 1
            forward_time = (forward_record_item[3] - forward_record_item[1])
            backward_time = (backward_record_item[3] - backward_record_item[1])
            processed_times.append((forward_record_item[0],
                                    forward_record_item[1] * 1000 * 1000,
                                    forward_time * 1000 * 1000, forward_record_item[2],
                                    backward_record_item[1] * 1000 * 1000,
                                    backward_time * 1000 * 1000, backward_record_item[2]))
        return processed_times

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
    
    def register_hooks(self, model):
        """
        [NEW!] Register hooks to the model for profiling.
        """
        def forward_pre_hook(module, input):
            start_time = time.time()
            if self.profiling_on:
                self.forward_stack.append((module, start_time, os.getpid()))
        
        def forward_hook(module, input, output):
            if not self.profiling_on or not self.forward_stack:
                return
            last_module, start_time, pid = self.forward_stack.pop()
            assert last_module == module, "Mismatch in forward hook stack"
            torch.cuda.synchronize()
            stop_time = time.time()
            self.record['forward'].append((module, start_time, pid, stop_time))

        def backward_pre_hook(module, grad_output):
            start_time = time.time()
            if self.profiling_on:
                self.record['backward'].append((module, start_time, os.getpid()))
            return tuple(g.clone() for g in grad_output)

        def backward_hook(module, grad_input, grad_output):
            if not self.profiling_on:
                return tuple(g.clone() if g is not None else None for g in grad_input)

            torch.cuda.synchronize()
            stop_time = time.time()

            # Match the last occurrence of the module in backward records
            for idx in reversed(range(len(self.record['backward']))):
                if self.record['backward'][idx][0] == module:
                    self.record['backward'][idx] = (
                        self.record['backward'][idx][0],  # module
                        self.record['backward'][idx][1],  # start_time
                        self.record['backward'][idx][2],  # pid
                        stop_time                         # stop_time
                    )
                    break
            return tuple(g.clone() if g is not None else None for g in grad_input)

        self.reset_hooks()
        for name, module in model.named_children():
            if isinstance(module, nn.Sequential) or hasattr(module, '__getitem__'):
                for i, submodule in enumerate(module):
                    sub_name = f"{name}[{i}]"
                    print(f"Registering hooks on: {sub_name}")
                    handle1 = submodule.register_forward_pre_hook(forward_pre_hook)
                    handle2 = submodule.register_forward_hook(forward_hook)
                    handle3 = submodule.register_full_backward_pre_hook(backward_pre_hook)
                    handle4 = submodule.register_full_backward_hook(backward_hook)
                    self.handles.extend([handle1, handle2, handle3, handle4])
            else:
                print(f"Registering hooks on: {name}")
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
