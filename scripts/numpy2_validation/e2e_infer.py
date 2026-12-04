# The tutorial notebook's flow (sections 2 and 4) as a script.
# raw tile -> project pre-transforms on GPU (FRNN kNN, pgeof, cut-pursuit, graphs)
# -> pretrained DALES checkpoint -> inference -> mIoU on the classes both label sets share.
# Needs a CUDA GPU. Usage (repo root):
#   PYTHONPATH=. python scripts/numpy2_validation/e2e_infer.py TILE.ply CKPT OUT.json
import sys, json, time, os, tempfile
import numpy as np, torch
out_json = sys.argv[3]
R = {"python": sys.version.split()[0], "numpy": np.__version__, "torch": torch.__version__,
     "cuda": torch.version.cuda, "gpu": torch.cuda.get_device_name(0)}
import torch_geometric, pytorch_lightning, torchmetrics, numba
R.update(pyg=torch_geometric.__version__, lightning=pytorch_lightning.__version__, torchmetrics=torchmetrics.__version__, numba=numba.__version__)

import hydra
from src.utils import init_config
from src.transforms import instantiate_datamodule_transforms, NAGRemoveKeys
from src.datasets.dales import read_dales_tile
from src.data import NAG
from src.metrics import ConfusionMatrix

torch.manual_seed(0)
data = read_dales_tile(sys.argv[1], intensity=True, semantic=True, instance=False, remap=True)
# keep a 150 m window so one T4 holds it without tiling
xy = data.pos[:, :2] - data.pos[:, :2].min(dim=0).values
data = data.select(torch.where((xy < 150).all(dim=1))[0])[0]
R["num_points"] = data.num_points
cfg = init_config(overrides=["experiment=semantic/dales"])
transforms_dict = instantiate_datamodule_transforms(cfg.datamodule)

t = time.time()
nag = transforms_dict['pre_transform'](data)
R["pre_transform_s"] = round(time.time() - t, 1)
R["nodes_per_level"] = [nag[i].num_nodes for i in range(nag.num_levels)]
R["level0_keys"] = sorted(nag[0].keys)

# HDF5 round trip of the real preprocessed NAG
p = os.path.join(tempfile.mkdtemp(), "nag.h5")
nag.save(p); nag_l = NAG.load(p)
assert [nag_l[i].num_nodes for i in range(nag_l.num_levels)] == R["nodes_per_level"]
assert torch.equal(nag_l[0].super_index, nag[0].super_index)
R["h5_mb"] = round(os.path.getsize(p) / 1e6, 1)

y0 = nag[0].y.clone()  # label histograms at voxel level
nag = NAGRemoveKeys(level=0, keys=[k for k in nag[0].keys if k not in cfg.datamodule.point_load_keys])(nag)
nag = NAGRemoveKeys(level='1+', keys=[k for k in nag[1].keys if k not in cfg.datamodule.segment_load_keys])(nag)
nag = nag.cuda()
nag = transforms_dict['on_device_test_transform'](nag)

model = hydra.utils.instantiate(cfg.model)
model = model._load_from_checkpoint(sys.argv[2])   # real pretrained checkpoint, torch>=2.6 loader
model = model.eval().to(nag.device)
t = time.time()
with torch.no_grad():
    output = model(nag)
R["inference_s"] = round(time.time() - t, 2)
pred0 = output.voxel_semantic_pred(super_index=nag[0].super_index).cpu()
assert pred0.shape[0] == nag[0].num_nodes

num_classes = cfg.datamodule.num_classes
cm = ConfusionMatrix(num_classes)
cm.update(pred0, y0)                      # histogram targets, void in the last column
iou = cm.iou()[0]
names = ['Ground', 'Vegetation', 'Cars', 'Trucks', 'Power lines', 'Fences', 'Poles', 'Buildings']
R["iou_shared_classes"] = {names[i]: round(float(iou[i]), 1) for i in (0, 1, 7)}
R["oa"] = round(float(cm.oa()), 1)
R["pred_hist"] = torch.bincount(pred0, minlength=num_classes).tolist()
R["nan_in_logits"] = bool(torch.isnan(output.logits[0] if isinstance(output.logits, (list, tuple)) else output.logits).any())
json.dump(R, open(out_json, "w"), indent=1)
print(json.dumps(R, indent=1))
