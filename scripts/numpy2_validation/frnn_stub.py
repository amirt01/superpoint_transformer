# FRNN is CUDA-only and cannot build on macOS or a CPU-only machine. Stub it so the rest
# of `src` imports. Import this first, or load it in pytest with `-p frnn_stub`.
import sys
from unittest.mock import MagicMock
sys.modules['src.dependencies.FRNN.frnn'] = MagicMock(name='frnn_stub')
import types
pkg = types.ModuleType('src.dependencies.FRNN'); pkg.frnn = sys.modules['src.dependencies.FRNN.frnn']; pkg.__path__ = []
sys.modules['src.dependencies.FRNN'] = pkg
