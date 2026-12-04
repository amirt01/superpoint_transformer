# Compare two ab_check.py outputs array by array.
# Usage: python scripts/numpy2_validation/ab_compare.py A.npz B.npz  (exit code 1 if any differ)
import sys
import numpy as np

a, b = np.load(sys.argv[1]), np.load(sys.argv[2])
keys = sorted(k for k in a.files if k != 'h5_path')  # h5_path is a temp file path
assert keys == sorted(k for k in b.files if k != 'h5_path'), "different sets of outputs"
diff = [
    k for k in keys
    if a[k].dtype != b[k].dtype or a[k].shape != b[k].shape
    or not np.array_equal(a[k], b[k], equal_nan=a[k].dtype.kind == 'f')]
print(f"{len(keys) - len(diff)}/{len(keys)} outputs bit-identical; different: {diff}")
sys.exit(bool(diff))
