"""HiCLE: historical context and learner ensemble with joint selection for sensor and event stream classification."""
__version__ = "1.1.0"   # defined first: the command-line module reads it while the package loads

from .features import SCALES, ContextFeatures
from .learners import LEARNERS
from .model import HiCLE, f1
from .datasets import load_example
from .quick import evaluate
from .cli import load_panel, split

__all__ = ["HiCLE", "ContextFeatures", "SCALES", "LEARNERS", "f1", "load_example", "evaluate", "load_panel", "split"]
