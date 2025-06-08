import pandas as pd
import numpy as np
import sys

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

print("tnet_compute_times[0][:5]:", np.array(tnet_compute_times))
print("tnet_output_activation_sizes[0][:5]:", tnet_accum_activation_sizes[5][:8])
print("tnet_parameter_sizes[0][:5]:", tnet_parameter_sizes[5][:8])


# ==========================================
bandwidth_gbps = 12  # GB/s
bandwidth_kbps = bandwidth_gbps * 1e6  # to KB/s
memory_limit_kb = 150000  # device memory constraint (per stage)
num_stages = 4  # for example
num_layers = snet_num_layers  # assume we're partitioning the student model

def get_comm_cost(i, j, stage_idx, total_stages):
    """
    i ~ j layer segment assigned to stage `stage_idx`
    Assume:
      - activation_size[i][j]: output activation size for this segment
    """
    if stage_idx == 0 or stage_idx == total_stages - 1:
        return 0.0  # No inter-stage communication at first or last stage
    act_size_kb = snet_output_activation_sizes[i][j]  # includes forward + backward
    return (2 * act_size_kb) / bandwidth_kbps  # seconds