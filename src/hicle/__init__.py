"""HiCLE: historical context and learner ensemble with joint selection for sensor and event stream classification."""
from .features import SCALES, ContextFeatures
from .learners import LEARNERS
from .model import HiCLE, f1
from .datasets import load_example
from .quick import evaluate

__all__ = ["HiCLE", "ContextFeatures", "SCALES", "LEARNERS", "f1", "load_example", "evaluate"]
__version__ = "1.0.0"
