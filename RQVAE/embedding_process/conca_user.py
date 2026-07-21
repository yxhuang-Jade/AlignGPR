import os

import numpy as np


dir_path = "/path/to/your/data_embedding/..."
file1 = os.path.join(dir_path, "user_emb.npy")
file2 = os.path.join(dir_path, "... .npy")
output_file = os.path.join(dir_path, "... .npy")

a = np.load(file1)
b = np.load(file2)

print(f"user_emb.npy original shape: {a.shape}")
print(f"CA_USER_PREF_deepseek.emb-qwen-td.npy shape: {b.shape}")

if a.shape[0] > 0:
    a = a[1:]
    print(f"user_emb.npy shape after removing the first row: {a.shape}")
else:
    print("Warning: user_emb.npy is empty; the first row cannot be removed.")

min_rows = min(a.shape[0], b.shape[0])
if a.shape[0] != b.shape[0]:
    print(f"Row count mismatch; using the first {min_rows} rows.")
    a = a[:min_rows]
    b = b[:min_rows]

c = np.concatenate([b, a], axis=1)
print(f"Concatenated shape: {c.shape}")

np.save(output_file, c)
print(f"Saved to: {output_file}")