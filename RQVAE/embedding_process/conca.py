import os

import numpy as np


dir_path = "/path/to/your/data_embedding/..."
file1 = os.path.join(dir_path, "poi_emb.npy")
file2 = os.path.join(dir_path, "... .npy")
output_file = os.path.join(dir_path, "... .emb.npy")

a = np.load(file1)
b = np.load(file2)

print(f"poi_emb.npy shape: {a.shape}")
print(f"CA_POI.emb-qwen-td.npy shape: {b.shape}")

min_rows = min(a.shape[0], b.shape[0])
if a.shape[0] != b.shape[0]:
    print(f"Row count mismatch; using the first {min_rows} rows.")
    a = a[:min_rows]
    b = b[:min_rows]

c = np.concatenate([b, a], axis=1)
print(f"Concatenated shape: {c.shape}")

np.save(output_file, c)
print(f"Saved to: {output_file}")