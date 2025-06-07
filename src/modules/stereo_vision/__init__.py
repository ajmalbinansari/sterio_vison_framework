# src/modules/stereo_vision/__init__.py

# Auto-import all implementations to trigger registration
from .implementations.sgbm_processor import SGBMStereoProcessor
from .implementations.bm_processor import BMStereoProcessor

__all__ = ['SGBMStereoProcessor', 'BMStereoProcessor']