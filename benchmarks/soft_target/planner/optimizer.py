import pandas as pd
import numpy as np
import sys
import torch


tnet_df = pd.read_csv('./profile/tnet.csv') # layer-wise
snet_df = pd.read_csv('./profile/snet.csv')

tnet_num_layers = len(tnet_df)
snet_num_layers = len(snet_df)

tnet_forward_times_ms = tnet_df['forward_time_ms'].tolist()
tnet_param_sizes_kb = tnet_df['parameter_size_kb'].tolist()
tnet_input_activation_sizes_kb = tnet_df['input_activation_size_kb'].tolist()
tnet_output_activation_sizes_kb = tnet_df['output_activation_size_kb'].tolist()
tnet_accum_activation_sizes_kb = tnet_df['accum_activation_size_kb'].tolist()
tnet_all_predecessor_ids = [[i - 1] if i > 0 else [] for i in range(tnet_num_layers)]

snet_forward_times_ms = snet_df['forward_time_ms'].tolist()
snet_backward_times_ms = snet_df['backward_time_ms'].tolist()
snet_param_sizes_kb = snet_df['parameter_size_kb'].tolist()
snet_input_activation_sizes_kb = snet_df['input_activation_size_kb'].tolist()
snet_output_activation_sizes_kb = snet_df['output_activation_size_kb'].tolist()
snet_accum_activation_sizes_kb = snet_df['accum_activation_size_kb'].tolist()
snet_all_predecessor_ids = [[i - 1] if i > 0 else [] for i in range(snet_num_layers)]


# Initialize matrices (upper triangular)
tnet_compute_times = np.zeros((tnet_num_layers + 1, tnet_num_layers), dtype=np.float32)
tnet_accum_activation_sizes = np.zeros((tnet_num_layers + 1, tnet_num_layers), dtype=np.float32)
tnet_parameter_sizes = np.zeros((tnet_num_layers + 1, tnet_num_layers), dtype=np.float32)

snet_compute_times = np.zeros((snet_num_layers + 1, snet_num_layers), dtype=np.float32)
snet_accum_activation_sizes = np.zeros((snet_num_layers + 1, snet_num_layers), dtype=np.float32)
snet_parameter_sizes = np.zeros((snet_num_layers + 1, snet_num_layers), dtype=np.float32)

for i in range(tnet_num_layers + 1):
    for j in range(i, tnet_num_layers):
        tnet_compute_times[i][j] = np.sum(tnet_forward_times_ms[i:j+1]) # Forward only
        tnet_accum_activation_sizes[i][j] = np.sum(tnet_accum_activation_sizes_kb[i:j+1])
        tnet_parameter_sizes[i][j] = np.sum(tnet_param_sizes_kb[i:j+1])

for i in range(snet_num_layers + 1):
    for j in range(i, snet_num_layers):
        snet_compute_times[i][j] = np.sum(snet_forward_times_ms[i:j+1]) + np.sum(snet_backward_times_ms[i:j+1])
        snet_accum_activation_sizes[i][j] = np.sum(snet_accum_activation_sizes_kb[i:j+1])
        snet_parameter_sizes[i][j] = np.sum(snet_param_sizes_kb[i:j+1])

# print("tnet_compute_times[0][:5]:", np.array(tnet_compute_times))
# print("tnet_output_activation_sizes[0][:5]:", tnet_accum_activation_sizes[5][:8])
# print("tnet_parameter_sizes[0][:5]:", tnet_parameter_sizes[5][:8])


# ==========================================
bandwidth_gbps = 12  # GB/s
bandwidth_kbps = bandwidth_gbps * 1024 * 1024  # GB/s → KB/s
device = torch.device("cuda:0")  # 첫 번째 GPU
total_memory = torch.cuda.get_device_properties(device).total_memory  # bytes   # device memory constraint (per stage)
total_memory_kb = total_memory / 1024  # Convert to KB
print(f"Total memory available on device: {total_memory_kb:.2f} KB")
num_stages = 4

def get_snet_stage_time(layer_i, layer_j, recv_act_size=0, recv_grad_size=0):
    fwd_time = np.sum(snet_forward_times_ms[layer_i:layer_j+1]) * 1e-3  # ms -> s
    bwd_time = np.sum(snet_backward_times_ms[layer_i:layer_j+1]) * 1e-3  # ms -> s
    
    last_layer = snet_num_layers - 1
    recv_act_time = 0
    recv_grad_time = 0
    
    if layer_i != 0:
        recv_act_size = snet_input_activation_sizes_kb[layer_i]
        recv_act_time = recv_act_size / bandwidth_kbps  # time to receive activations in seconds
    if layer_j != last_layer:
        recv_grad_size = snet_output_activation_sizes_kb[layer_j]
        recv_grad_time = recv_grad_size / bandwidth_kbps  # time to receive gradients in seconds

    snet_total_time = recv_act_time + fwd_time + recv_grad_time + bwd_time
    return snet_total_time

def get_tnet_stage_time(layer_i, layer_j, recv_act_size=0):
    fwd_time = np.sum(tnet_forward_times_ms[layer_i:layer_j+1]) * 1e-3  # ms -> s
    recv_act_time = 0
    
    if layer_i != 0:
        recv_act_size = tnet_input_activation_sizes_kb[layer_i]
        recv_act_time = recv_act_size / bandwidth_kbps  # time to receive activations in seconds

    tnet_total_time = recv_act_time + fwd_time
    return tnet_total_time

def get_snet_stage_memory(layer_i, layer_j):
    act_mem = np.sum(snet_accum_activation_sizes_kb[layer_i:layer_j+1])
    param_mem = np.sum(snet_param_sizes_kb[layer_i:layer_j+1])
    return act_mem + param_mem

def get_tnet_stage_memory(layer_i, layer_j):
    act_mem = np.sum(tnet_accum_activation_sizes_kb[layer_i:layer_j+1])
    param_mem = np.sum(tnet_param_sizes_kb[layer_i:layer_j+1])
    return act_mem + param_mem


snet_dp = np.full((snet_num_layers + 1, num_stages + 1), np.inf)
tnet_dp = np.full((tnet_num_layers + 1, num_stages + 1), np.inf)
snet_partition = np.full((snet_num_layers + 1, num_stages + 1), -1)
tnet_partition = np.full((tnet_num_layers + 1, num_stages + 1), -1)

snet_dp[0][0] = 0  # base case
tnet_dp[0][0] = 0  # base case

for i in range(1, snet_num_layers+1):
    for s in range(1, num_stages+1):
        for j in range(s-1, i):
            snet_time = get_snet_stage_time(j, i-1)
            candidate = max(snet_dp[j][s-1], snet_time)
            if candidate < snet_dp[i][s]:
                snet_dp[i][s] = candidate
                snet_partition[i][s] = j

for i in range(1, tnet_num_layers+1):
    for s in range(1, num_stages+1):
        for j in range(s-1, i):
            tnet_time = get_tnet_stage_time(j, i-1)
            candidate = max(tnet_dp[j][s-1], tnet_time)
            if candidate < tnet_dp[i][s]:
                tnet_dp[i][s] = candidate
                tnet_partition[i][s] = j


def reconstruct_partition(partition_table, num_layers, num_stages):
    lengths = []
    curr_layer = num_layers
    for s in reversed(range(1, num_stages + 1)):
        prev_layer = partition_table[curr_layer][s]
        lengths.append(curr_layer - prev_layer)
        curr_layer = prev_layer
    return list(reversed(lengths))

def partition_to_indices(partition_lengths):
    indices = []
    start = 0
    for length in partition_lengths:
        end = start + length
        indices.append((start, end))
        start = end
    return indices

snet_split = reconstruct_partition(snet_partition, snet_num_layers, num_stages)
tnet_split = reconstruct_partition(tnet_partition, tnet_num_layers, num_stages)

print("SNet partition:", snet_split)
print("TNet partition:", tnet_split)

def check_memory_constraints_with_recompute(partition_lengths, get_stage_memory, input_activation_kb_list, total_memory_kb):
    indices = partition_to_indices(partition_lengths)
    result = []

    for i, (start, end) in enumerate(indices):
        normal_mem = get_stage_memory(start, end - 1)
        input_activation = input_activation_kb_list[start]
        param_mem = normal_mem - np.sum(input_activation_kb_list[start:end])  # 제거된 전체 act에서 param 추정

        recomputed_mem = param_mem + input_activation  # activation 대신 input act 하나만 유지

        if normal_mem <= total_memory_kb:
            result.append(("OK", normal_mem))
        elif recomputed_mem <= total_memory_kb:
            result.append(("RECOMPUTE", recomputed_mem))
        else:
            result.append(("FAIL", normal_mem))
    return result

snet_mem_status = check_memory_constraints_with_recompute(
    snet_split,
    get_snet_stage_memory,
    snet_input_activation_sizes_kb,
    total_memory_kb
)

tnet_mem_status = check_memory_constraints_with_recompute(
    tnet_split,
    get_tnet_stage_memory,
    tnet_input_activation_sizes_kb,
    total_memory_kb
)

for i, (snet, tnet) in enumerate(zip(snet_mem_status, tnet_mem_status)):
    print(f"Stage {i}: SNet = {snet}, TNet = {tnet}")