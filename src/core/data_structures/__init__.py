"""
Data structures package initialization
"""
from .detection_data import (
    DetectionType,
    BoundingBox,
    DetectionResult,
    DetectionSet,
    COCO_CLASSES,
    get_class_name,
    create_detection_result
)

__all__ = [
    'DetectionType',
    'BoundingBox',
    'DetectionResult',
    'DetectionSet',
    'COCO_CLASSES',
    'get_class_name',
    'create_detection_result'
]
