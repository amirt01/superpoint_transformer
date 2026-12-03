import os

# torch>=2.6 defaults `torch.load` to `weights_only=True`, which rejects
# our checkpoints (they pickle hydra partials as hyperparameters)
os.environ.setdefault('TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD', '1')

from .debug import is_debug_enabled, debug, set_debug
import src.data
import src.datasets
import src.datamodules
import src.loader
import src.metrics
import src.models
import src.nn
import src.transforms
import src.utils
import src.visualization

__version__ = '3.0.0'

__all__ = [
    'is_debug_enabled',
    'debug',
    'set_debug',
    'src',
    '__version__']
