
import pandas as pd
import numpy as np

tnet_df = pd.read_csv('./profile/tnet.csv')
snet_df = pd.read_csv('./profile/snet.csv')

tnet_num_layers = len(tnet_df)
snet_num_layers = len(snet_df)

tnet_forward_times = tnet_df['forward_time'].values
tnet_param_sizes = tnet_df['num_param'].values * 4  # float32 (4 bytes)
tnet_activation_sizes = tnet_df['output_activation_size'].values
tnet_output_activation_sizes = tnet_df['output_activation_size'].tolist()  # List[float], len = tnet_num_layers
tnet_all_predecessor_ids = [[i - 1] if i > 0 else [] for i in range(tnet_num_layers)]

snet_forward_times = snet_df['forward_time'].values
snet_backward_times = snet_df['backward_time'].values
snet_param_sizes = snet_df['num_param'].values * 4  # float32 (4 bytes)
snet_activation_sizes = snet_df['output_activation_size'].values
snet_output_activation_sizes = snet_df['output_activation_size'].tolist()  # List[float], len = snet_num_layers
snet_all_predecessor_ids = [[i - 1] if i > 0 else [] for i in range(snet_num_layers)]


# Initialize matrices (upper triangular)
snet_compute_times = np.full((snet_num_layers + 1, snet_num_layers), None)
snet_activation_sizes = np.full((snet_num_layers + 1, snet_num_layers), None)
snet_parameter_sizes = np.full((snet_num_layers + 1, snet_num_layers), None)

for i in range(snet_num_layers + 1):
    for j in range(i, snet_num_layers):
        snet_compute_times[i][j] = np.sum(snet_forward_times[i:j+1]) + np.sum(snet_backward_times[i:j+1])
        snet_activation_sizes[i][j] = np.sum(snet_activation_sizes[i:j+1]) * 2  # Forward + Gradient
        snet_parameter_sizes[i][j] = np.sum(snet_param_sizes[i:j+1])
        
print("snet_compute_times[0][:5]:", snet_compute_times[5][:8])
print("snet_activation_sizes[0][:5]:", snet_activation_sizes[5][:8])
print("snet_parameter_sizes[0][:5]:", snet_parameter_sizes[5][:8])