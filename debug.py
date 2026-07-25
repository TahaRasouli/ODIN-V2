import os
import torch

# Path to your processed mini dataset directory
processed_dir = "/mount/studenten/projects/rasoulta/nuplan/dataset/processed/mini_processed"

# Find the first .pt file in the directory
pt_files = [f for f in os.listdir(processed_dir) if f.endswith(".pt")]
if not pt_files:
    raise FileNotFoundError(f"No .pt files found in {processed_dir}")

sample_path = os.path.join(processed_dir, pt_files[0])
print(f"Inspecting file: sample_path\n")

# Load the file
data = torch.load(sample_path, map_location="cpu")

# Iterate through all attributes stored in the TemporalData object
for key, value in data.to_dict().items():
    if torch.is_tensor(value):
        print(f"  {key}: Tensor | shape = {tuple(value.shape)} | dtype = {value.dtype}")
    elif isinstance(value, (list, tuple)):
        print(f"  {key}: List/Tuple | length = {len(value)} | first item type = {type(value[0]) if len(value) > 0 else 'empty'}")
    else:
        print(f"  {key}: {type(value)} | value = {value}")
