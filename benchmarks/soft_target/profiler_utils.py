from typing import Optional
from pathlib import Path
from threading import Thread
from queue import Queue
from collections import defaultdict
import pynvml as nvml

class GpuTaskProfiler:
    def __init__(self, output_dir: str = "profiling_logs", filename: str = "gpu_task_summary.txt"):
        self.queue = Queue()
        self.output_dir = Path(output_dir)
        self.output_file = self.output_dir / filename
        self.records = []
        self.running = True
        self.thread = Thread(target=self._thread_logger, name="ProfilerThread", daemon=True)
        self.thread.start()
        print(f"[Profiler] Logging to {filename}")

    def log(self, task_name, device_id, batch_id, ubatch_id, partition_id, is_target, time_ms, mem, max_mem):
        self.queue.put({
            'task_name': task_name,
            'device': device_id,
            'batch_id': batch_id,
            'ubatch_id': ubatch_id,
            'partition': partition_id,
            'target': is_target,
            'time_ms': time_ms,
            'mem_MB': mem,
            'max_mem_MB': max_mem
        })
    
    def _thread_logger(self):
        while self.running or not self.queue.empty():
            try:
                record = self.queue.get()
                if record == "STOP":
                    break
                self.records.append(record)
            except:
                continue
        self._save_summary()

    def stop(self):
        self.running = False
        self.queue.put("STOP")
        self.thread.join()

    def _save_summary(self):
        self.output_dir.mkdir(parents=True, exist_ok=True)
        with open(self.output_file, 'w') as f:
            by_step = defaultdict(list)
            for record in self.records:
                by_step[record['batch_id']].append(record)

            for step, records in sorted(by_step.items()):
                f.write(f"\n====== Step {step} ======\n")
                for record in records:
                    f.write(f"[GPU {record['device']}] Task={record['task_name']:<20} | "
                            f"Batch={record['batch_id']:<3} UBatch={record['ubatch_id']} "
                            f"Partition={record['partition']} Target={record['target']} | "
                            f"Time={record['time_ms']:.2f} ms | Mem={record['mem_MB']:.2f} MB | MaxMem={record['max_mem_MB']:.2f} MB\n")
        print(f"Profiling summary saved to {self.output_file}")

gpu_task_profiler_instance: Optional[GpuTaskProfiler] = None

def init_gpu_task_profiler(*args, **kwargs):
    global gpu_task_profiler_instance
    gpu_task_profiler_instance = GpuTaskProfiler(*args, **kwargs)

def stop_gpu_task_profiler():
    global gpu_task_profiler_instance
    if gpu_task_profiler_instance is not None:
        gpu_task_profiler_instance.stop()

def create_compute_profile_hooks(task_name, task_fn):
    def wrapped_fn(ctx, task):
        import torch
        import time
        # import torch.cuda.nvtx as nvtx

        # === One-time NVML init and handle caching ===
        if not hasattr(wrapped_fn, "nvml_initialized"):
            nvml.nvmlInit()
            device_count = nvml.nvmlDeviceGetCount()
            wrapped_fn.gpu_handles = [nvml.nvmlDeviceGetHandleByIndex(i) for i in range(device_count)]
            wrapped_fn.nvml_initialized = True
        
        # === NVTX tracing condition ===
        # do_nvtx_trace = task.batch_id is not None and 6 <= task.batch_id <= 10
        # if do_nvtx_trace:
        #     label = (
        #         f"Task={task_name:<20} | "
        #         f"Batch={task.batch_id:<3} UBatch={task.ubatch_id:<2} | "
        #         f"Partition={task.partition_id} Target={task.is_target} | "
        #         f"GPU={ctx.device_id}"
        #     )
        #     nvtx.range_push(label)
        
        # === Timing setup ===
        torch.cuda.synchronize()
        start_time = time.time()
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()

        try:
            result = task_fn(ctx, task)
        except Exception as e:
            print(f"[GPU {ctx.device_id}] Exception during task {task_name}: {e}")
            # if do_nvtx_trace:
            #     nvtx.range_pop()
            raise

        end.record()
        torch.cuda.synchronize()
        # if do_nvtx_trace:
        #     nvtx.range_pop()

        # === Time and memory ===
        start_time_str = f"{start_time:.6f}"
        elapsed = start.elapsed_time(end)  # ms
        mem = torch.cuda.memory_allocated(ctx.device_id) / (1024 ** 2)
        max_mem = torch.cuda.max_memory_allocated(ctx.device_id) / (1024 ** 2)

        if task.batch_id >= 6 and task.batch_id <= 10:
            has_device_id = ctx.device_id in range(len(wrapped_fn.gpu_handles))
            if has_device_id:
            # === NVML metrics ===
                handle = wrapped_fn.gpu_handles[ctx.device_id]
                util = nvml.nvmlDeviceGetUtilizationRates(handle)
                power = nvml.nvmlDeviceGetPowerUsage(handle) / 1000.0  # W
                power_limit = nvml.nvmlDeviceGetPowerManagementLimit(handle) / 1000.0  # W
                print(f"[GPU {ctx.device_id}] Task={task_name:<20} | Batch={task.batch_id:<3} UBatch={task.ubatch_id:<2} "
                    f"| Partition={task.partition_id} Target={task.is_target} "
                    f"| StartTime={start_time_str} | Time={elapsed:.2f} ms | Mem={mem:.2f} MB | MaxMem={max_mem:.2f} MB | GpuUtil={util.gpu}% | Power={power:.2f}/{power_limit:.2f}W")
            else:
                print(f"[GPU {ctx.device_id}] Task={task_name:<20} | Batch={task.batch_id:<3} UBatch={task.ubatch_id:<2} "
                    f"| Partition={task.partition_id} Target={task.is_target} "
                    f"| StartTime={start_time_str} | Time={elapsed:.2f} ms | Mem={mem:.2f} MB | MaxMem={max_mem:.2f} MB")

        #     print(f"[GPU {ctx.device_id}] Task={task_name:<20} | Batch={task.batch_id:<3} UBatch={task.ubatch_id:<2} "
        #         f"| Partition={task.partition_id} Target={task.is_target} "
        #         f"| StartTime={start_time_str} | Time={elapsed:.2f} ms | Mem={mem:.2f} MB | MaxMem={max_mem:.2f} MB | GpuUtil={util.gpu}% | Power={power:.2f}/{power_limit:.2f}W")

        # if gpu_task_profiler_instance is not None:
        #     gpu_task_profiler_instance.log(
        #         task_name, ctx.device_id, task.batch_id, task.ubatch_id,
        #         task.partition_id, task.is_target, elapsed, mem, max_mem
        #     )

        return result
    return wrapped_fn


# class GPUUtilLogger:
#     def __init__(self, interval=0.1, output_file="gpu_utilization_log.csv"):
#         self.interval = interval
#         self.output_file = output_file
#         self.running = False
#         self.thread = threading.Thread(target=self._log_gpu_util)
    
#     def start(self):
#         # nvmlInit()
#         nvml.nvmlInit()
#         self.running = True
#         with open(self.output_file, "w") as f:
#             f.write("timestamp,gpu_id,utilization_gpu(%),utilization_mem(%),memory_used_MB,memory_total_MB\n")
#         self.thread.start()

#     def _log_gpu_util(self):
#         num_gpus = nvml.nvmlDeviceGetCount()
#         while self.running:
#             timestamp = time.time()
#             with open(self.output_file, "a") as f:
#                 for gpu_id in range(num_gpus):
#                     handle = nvml.nvmlDeviceGetHandleByIndex(gpu_id)
#                     util = nvml.nvmlDeviceGetUtilizationRates(handle)
#                     power = nvml.nvmlDeviceGetPowerUsage(handle) / 1000.0 # W to kW
#                     power_limit = nvml.nvmlDeviceGetPowerManagementLimit(handle) / 1000.0 # W to kW
#                     mem_info = nvml.nvmlDeviceGetMemoryInfo(handle)
#                     f.write(f"{timestamp:.4f},{gpu_id},{util.gpu},{util.memory},{mem_info.used / 1024**2:.2f},{mem_info.total / 1024**2:.2f},{power},{power_limit}\n")
# # file1.write('{datetime.datetime.now().time()}, gpu{i}, {util.gpu}%. {util.memory}%, {memory_info.used >> 20}Mib/{memory_info.total >> 20}Mib, {power}W/{power_limit}W, {temp}C, {clock}mz\n'

#             time.sleep(self.interval)

#     def stop(self):
#         self.running = False
#         self.thread.join()
#         nvml.nvmlShutdown()