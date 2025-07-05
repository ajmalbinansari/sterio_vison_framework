"""
Interfaces package initialization
"""
from .object_detection import (
    IObjectDetector, 
    IBoundingBoxDetector, 
    ISegmentationDetector,
    DetectionError,
    ModelLoadError,
    InferenceError
)

__all__ = [
    'IObjectDetector', 
    'IBoundingBoxDetector', 
    'ISegmentationDetector',
    'DetectionError',
    'ModelLoadError', 
    'InferenceError'
]
