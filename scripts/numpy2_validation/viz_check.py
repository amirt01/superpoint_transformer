# Drive visualization.show() (plotly + the np.isin error-highlight path) without a display.
# Usage (repo root): PYTHONPATH=scripts/numpy2_validation:. python scripts/numpy2_validation/viz_check.py
import frnn_stub, sys, torch, numpy as np, plotly
from src.data import Data, NAG, Cluster
from src.visualization import show
g = torch.Generator().manual_seed(0)
N, C = 2000, 4
pos = torch.rand(N, 3, generator=g)
si = (pos[:, 0] * 8).long()
order = si.argsort()
ptr = torch.cat([torch.tensor([0]), torch.bincount(si, minlength=8).cumsum(0)])
y = torch.randint(0, C + 1, (N,), generator=g)          # label C is void
pred = torch.where(torch.rand(N, generator=g) < 0.8, y.clamp(max=C - 1), torch.randint(0, C, (N,), generator=g))
d0 = Data(pos=pos, rgb=torch.rand(N, 3, generator=g), y=y, semantic_pred=pred, super_index=si)
d1 = Data(pos=torch.stack([pos[si == i].mean(0) for i in range(8)]), sub=Cluster(ptr, order))
out = show(NAG([d0, d1]), display=False, class_names=[f"c{i}" for i in range(C)] + ["void"],
           void_classes=[C], num_classes=C, max_points=N)
fig = out["figure"] if isinstance(out, dict) else out
names = [t.name for t in fig.data]
print("plotly", plotly.__version__, "numpy", np.__version__, "-> figure with", len(fig.data), "traces")
n_err = int(((pred != y) & (y != C)).sum()); err = [t for t in fig.data if t.x is not None and len(t.x) == n_err]; assert err, (n_err, [len(t.x) for t in fig.data]); print("error-highlight trace has", n_err, "points (matches expected mislabeled non-void count)")
html = fig.to_html(include_plotlyjs=False)
print("to_html OK,", len(html), "chars")
