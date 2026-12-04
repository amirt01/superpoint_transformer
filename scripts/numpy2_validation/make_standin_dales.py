# Cut three crops out of one public aerial LiDAR tile (LAS/LAZ with
# ASPRS classification) and write them as DALES-format PLYs under the names of the
# three base tiles MiniDALES reads (first train, first val, first test tile).
# This is NOT DALES; it only lets the project's real train.py / eval.py code paths
# run on a GPU without the form-gated dataset.
# Usage (repo root): python scripts/numpy2_validation/make_standin_dales.py TILE.las data/dales
# Needs `pip install "laspy[lazrs]"`, which install.sh does not install.
import sys, os
import numpy as np, laspy
from plyfile import PlyData, PlyElement

src, root = sys.argv[1], sys.argv[2]
tiles = [("train", "5080_54435_new"), ("train", "5145_54340_new"), ("test", "5080_54470_new")]
# ASPRS -> DALES raw ids (0 unknown, 1 ground, 2 vegetation, 8 buildings)
ASPRS2DALES = np.zeros(256, dtype=np.int32)
ASPRS2DALES[2] = 1; ASPRS2DALES[[3, 4, 5]] = 2; ASPRS2DALES[6] = 8

las = laspy.read(src)
# horizontal unit: tiles in US survey feet / feet say so in their CRS record
crs_text = " ".join(str(getattr(v, a)) for v in las.header.vlrs for a in ("string", "strings") if hasattr(v, a)).lower()
scale = 0.3048006 if ("foot" in crs_text or "ftus" in crs_text or "feet" in crs_text) else 1.0
x, y, z = (np.asarray(las.x) * scale, np.asarray(las.y) * scale, np.asarray(las.z) * scale)
cls = np.asarray(las.classification).astype(np.int64)
inten = np.asarray(las.intensity).astype(np.float32)
ex, ey = x.max() - x.min(), y.max() - y.min()
print(f"read {len(x):,} points; unit scale {scale}; extent {ex:.0f} x {ey:.0f} m; "
      f"density {len(x) / (ex * ey):.1f} pts/m2; ASPRS classes {dict(zip(*np.unique(cls, return_counts=True)))}")
# three of the four quadrants of the tile
hx, hy = ex / 2, ey / 2
origins = [(x.min(), y.min()), (x.min() + hx, y.min()), (x.min(), y.min() + hy)]
i99 = max(float(np.percentile(inten, 99)), 1.0)
for (stage, t), (ox, oy) in zip(tiles, origins):
    os.makedirs(os.path.join(root, "raw", stage), exist_ok=True)
    m = (x >= ox) & (x < ox + hx) & (y >= oy) & (y < oy + hy)
    n = int(m.sum())
    v = np.empty(n, dtype=[("x", "f4"), ("y", "f4"), ("z", "f4"), ("intensity", "f4"), ("sem_class", "i4"), ("ins_class", "i4")])
    v["x"], v["y"], v["z"] = x[m] - ox, y[m] - oy, z[m] - z.min()
    v["intensity"] = inten[m] / i99 * 60000   # the DALES reader clips intensity at 60000
    v["sem_class"] = ASPRS2DALES[cls[m]]
    v["ins_class"] = 0
    PlyData([PlyElement.describe(v, "testing")]).write(os.path.join(root, "raw", stage, t + ".ply"))
    print(f"{stage}/{t}.ply: {n:,} points ({hx:.0f} x {hy:.0f} m), DALES labels {dict(zip(*np.unique(v['sem_class'], return_counts=True)))}")
