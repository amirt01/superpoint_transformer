# A/B harness: run the numpy-facing CPU parts of the SPT
# pipeline on a seeded synthetic cloud and dump the outputs to an .npz, so
# two environments (numpy 1.x vs 2.x) can be compared.
# Usage (repo root): PYTHONPATH=scripts/numpy2_validation:. python scripts/numpy2_validation/ab_check.py OUT.npz [HDF5_TO_CROSS_LOAD]
# Compare two outputs with ab_compare.py. See docs/numpy2_validation.md.
import frnn_stub  # noqa: F401  FRNN is CUDA-only; not exercised here
import sys, os, tempfile, warnings
import numpy as np
import torch

warnings.simplefilter("default")
out_path = sys.argv[1]
cross_h5 = sys.argv[2] if len(sys.argv) > 2 else None
R = {}

import src  # noqa: E402
from src.data import Data, NAG, Cluster  # noqa: E402
from src.utils.geometry import geometric_features_pgeof  # noqa: E402
from src.utils.tensor import fast_repeat, fast_zeros, fast_randperm  # noqa: E402
from src.utils.color import (  # noqa: E402
    rgb_to_plotly_rgb, int_to_plotly_rgb, feats_to_plotly_rgb)
from src.metrics.semantic import ConfusionMatrix, save_confusion_matrix  # noqa: E402
from pycut_pursuit.cp_d0_dist import cp_d0_dist  # noqa: E402
from grid_graph import edge_list_to_forward_star  # noqa: E402

# --- seeded synthetic scene: ground plane + box + fuzzy blob ---------------
g = torch.Generator().manual_seed(0)
ground = torch.rand(6000, 3, generator=g) * torch.tensor([10., 10., 0.02])
box = torch.rand(3000, 3, generator=g) * torch.tensor([2., 2., 2.]) + torch.tensor([4., 4., 0.])
box[:, 0] = box[:, 0].round()  # snap to two faces
blob = torch.randn(3000, 3, generator=g) * 0.4 + torch.tensor([7., 2., 1.5])
xyz = torch.cat([ground, box, blob]).float()
N, K = xyz.shape[0], 25

# CPU kNN stand-in for FRNN
d = torch.cdist(xyz, xyz)
dist, nn = d.topk(K + 1, largest=False)
nn, dist = nn[:, 1:], dist[:, 1:]

# --- (a) pgeof geometric features, via the project's own wrapper -----------
feats = geometric_features_pgeof(xyz, nn, k_min=5)
for k, v in feats.items():
    R[f"pgeof_{k}"] = v.numpy()
feats_opt = geometric_features_pgeof(xyz, nn, k_min=5, k_step=1, k_min_search=10)
R["pgeof_opt_planarity"] = feats_opt["planarity"].numpy()

# --- (b) cut-pursuit partition, same array prep as transforms/partition.py --
x_feat = torch.cat([feats[k] for k in ("linearity", "planarity", "scattering", "verticality")], dim=1)
src_idx = torch.arange(N).repeat_interleave(10)
edge_index = torch.stack([src_idx, nn[:, :10].reshape(-1)])
edge_attr = 1 / (1 + dist[:, :10].reshape(-1) / dist[:, :10].mean())
reg, cut, sw, n_dim, n_feat = 0.1, 10, 0.1, 3, 4

source_csr, target, reindex = edge_list_to_forward_star(
    N, edge_index.T.contiguous().cpu().numpy())
source_csr = source_csr.astype('uint32')
target = target.astype('uint32')
edge_weights = edge_attr.cpu().numpy()[reindex] * reg
pos_offset = xyz.mean(dim=0)
x = torch.cat((xyz - pos_offset, x_feat), dim=1)
x = np.asfortranarray(x.cpu().numpy().T)
node_size = torch.ones(N, dtype=torch.long).float().cpu().numpy()
coor_weights = np.ones(n_dim + n_feat, dtype=np.float32)
coor_weights[:n_dim] *= sw
R["cp_edge_weights_dtype"] = np.array(str(edge_weights.dtype))

super_index, x_c, cluster, edges, times = cp_d0_dist(
    n_dim + n_feat, x, source_csr, target,
    edge_weights=edge_weights, vert_weights=node_size,
    coor_weights=coor_weights, min_comp_weight=cut, cp_dif_tol=1e-2,
    cp_it_max=10, split_damp_ratio=0.7, verbose=False,
    max_num_threads=1,  # single thread so the A/B is deterministic
    balance_parallel_split=True, compute_Time=True, compute_List=True,
    compute_Graph=True)
R["cp_super_index"] = super_index.astype('int64')
R["cp_x_c"] = x_c
R["cp_edges_ptr"] = edges[0].astype('int64')
R["cp_edges_tgt"] = edges[1].astype('int64')
R["cp_edges_w"] = edges[2] / reg
R["cp_reindex"] = np.asarray(reindex).astype('int64')
R["cp_dtypes"] = np.array("|".join(str(a.dtype) for a in (super_index, x_c, cluster[0], edges[0], edges[1], edges[2], times)))
print(f"cut-pursuit: {N} points -> {len(cluster)} superpoints")

# --- (c) project Data/Cluster/NAG -> HDF5 -> load round trip ---------------
si = torch.from_numpy(super_index.astype('int64'))
size = torch.tensor([c.shape[0] for c in cluster], dtype=torch.long)
pointer = torch.cat([torch.tensor([0]), size.cumsum(0)])
value = torch.cat([torch.from_numpy(c.astype('int64')) for c in cluster])
d0 = Data(pos=xyz, x=x_feat, y=torch.randint(0, 5, (N,), generator=g), super_index=si)
d1 = Data(pos=torch.from_numpy(x_c[:3].T) + pos_offset, sub=Cluster(pointer, value))
nag = NAG([d0, d1])
tmp = os.path.join(tempfile.mkdtemp(), f"nag_np{np.__version__}.h5")
nag.save(tmp)
nag2 = NAG.load(tmp)
assert torch.equal(nag2[0].super_index, si) and torch.allclose(nag2[0].pos, xyz)
assert torch.equal(nag2[1].sub.points, value)
R["h5_path"] = np.array(tmp)
print("HDF5 round trip OK:", tmp)
if cross_h5:
    other = NAG.load(cross_h5)
    assert torch.equal(other[0].super_index, si), "cross-version partition differs"
    assert torch.allclose(other[0].pos, xyz) and torch.equal(other[1].sub.points, value)
    print("cross-version HDF5 load OK:", cross_h5)

# --- (d) numba helpers ------------------------------------------------------
rep = torch.randint(0, 4, (1000,), generator=g)
R["fast_repeat"] = fast_repeat(torch.arange(1000), rep).numpy()
assert torch.equal(torch.from_numpy(R["fast_repeat"]), torch.arange(1000).repeat_interleave(rep))
z = fast_zeros(1000, 3)
R["fast_zeros_dtype"] = np.array(str(z.dtype))
p = fast_randperm(200000)
assert p.sort().values.equal(torch.arange(200000))

# --- (e) metrics ------------------------------------------------------------
C = 5
cmx = ConfusionMatrix(C)
y = torch.randint(0, C, (N,), generator=g)
pred = torch.where(torch.rand(N, generator=g) < 0.7, y, torch.randint(0, C, (N,), generator=g))
cmx.update(pred, y)
R["cm"] = cmx.confmat.numpy()
R["cm_miou"] = np.asarray(float(cmx.miou()))
R["cm_oa"] = np.asarray(float(cmx.oa()))
R["cm_iou"] = cmx.iou()[0].numpy()
import matplotlib  # noqa: E402
matplotlib.use("Agg")
cm_dir = tempfile.mkdtemp()
save_confusion_matrix(cmx.confmat, cm_dir, [str(i) for i in range(C)])
print("save_confusion_matrix wrote:", sorted(os.listdir(cm_dir)))

# --- (f) color helpers (numpy <-> plotly) -----------------------------------
R["color_rgb"] = np.array(rgb_to_plotly_rgb(torch.rand(50, 3, generator=g)))
R["color_int"] = np.array(int_to_plotly_rgb(torch.arange(20)))
R["color_feats"] = np.array(feats_to_plotly_rgb(torch.rand(50, 1, generator=g)))

np.savez(out_path, **R)
print(f"python {sys.version.split()[0]} numpy {np.__version__} torch {torch.__version__} -> wrote {len(R)} arrays to {out_path}")
