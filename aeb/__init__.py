"""Camera-based Autonomous Emergency Braking (AEB) with a pretrained YOLO detector."""
from .config import Config, load_config
from .controller import AEBController, AEBOutput, AEBState
from .perception import CameraModel, Detection, Measurement, RangeEstimator
from .tracker import Track, Tracker

__all__ = [
    "Config", "load_config", "AEBController", "AEBOutput", "AEBState",
    "CameraModel", "Detection", "Measurement", "RangeEstimator", "Track", "Tracker",
]
__version__ = "0.1.0"
