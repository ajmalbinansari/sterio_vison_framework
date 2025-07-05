# src/core/data_structures/detection_data.py

from dataclasses import dataclass
from enum import Enum
from typing import Dict,Any,List, Tuple, Union, Optional
import numpy as np
from datetime import datetime


class DetectionType(Enum):
    BOUNDING_BOX = "bbox"
    SEGMENTATION = "segmentation"
    KEYPOINTS = "keypoints"


@dataclass
class BoundingBox:
    """Standard bounding box representation"""
    x: float        # Top-left X coordinate
    y: float        # Top-left Y coordinate
    width: float    # Box width
    height: float   # Box height
    
    @property
    def center(self) -> Tuple[float, float]:
        return (self.x + self.width/2, self.y + self.height/2)
    
    @property
    def area(self) -> float:
        return self.width * self.height
    
    @property
    def x2(self) -> float:
        """Right edge x coordinate"""
        return self.x + self.width
    
    @property
    def y2(self) -> float:
        """Bottom edge y coordinate"""
        return self.y + self.height
    
    def to_xyxy(self) -> Tuple[float, float, float, float]:
        """Convert to (x1, y1, x2, y2) format"""
        return (self.x, self.y, self.x2, self.y2)
    
    def to_xywh(self) -> Tuple[float, float, float, float]:
        """Convert to (x, y, width, height) format"""
        return (self.x, self.y, self.width, self.height)
    
    def iou(self, other: 'BoundingBox') -> float:
        """Calculate Intersection over Union with another bounding box"""
        # Calculate intersection area
        x1 = max(self.x, other.x)
        y1 = max(self.y, other.y)
        x2 = min(self.x2, other.x2)
        y2 = min(self.y2, other.y2)
        
        if x2 <= x1 or y2 <= y1:
            return 0.0
        
        intersection = (x2 - x1) * (y2 - y1)
        union = self.area + other.area - intersection
        
        return intersection / union if union > 0 else 0.0
    
    @classmethod
    def from_xyxy(cls, x1: float, y1: float, x2: float, y2: float) -> 'BoundingBox':
        """Create bounding box from (x1, y1, x2, y2) coordinates"""
        return cls(x=x1, y=y1, width=x2-x1, height=y2-y1)
    
    @classmethod
    def from_center(cls, cx: float, cy: float, width: float, height: float) -> 'BoundingBox':
        """Create bounding box from center coordinates and dimensions"""
        return cls(x=cx-width/2, y=cy-height/2, width=width, height=height)


@dataclass
class DetectionResult:
    """Standard detection result"""
    detection_id: str
    class_id: int
    class_name: str
    confidence: float
    detection_type: DetectionType
    
    # Detection-specific data (one will be None based on type)
    bounding_box: Optional[BoundingBox] = None
    segmentation_mask: Optional[np.ndarray] = None  # Shape: (H, W), dtype: bool
    keypoints: Optional[List[Tuple[float, float]]] = None
    
    # Metadata
    timestamp: datetime = None
    processing_time_ms: float = 0.0
    raw_output: Optional[dict] = None  # Store raw model output
    
    def __post_init__(self):
        if self.timestamp is None:
            self.timestamp = datetime.now()
    
    def get_center_point(self) -> Tuple[float, float]:
        """Get center point regardless of detection type"""
        if self.bounding_box:
            return self.bounding_box.center
        elif self.segmentation_mask is not None:
            # Calculate centroid of mask
            y_coords, x_coords = np.where(self.segmentation_mask)
            if len(x_coords) > 0:
                return (float(np.mean(x_coords)), float(np.mean(y_coords)))
            else:
                return (0.0, 0.0)
        elif self.keypoints:
            # Calculate average of keypoints
            x_avg = sum(kp[0] for kp in self.keypoints) / len(self.keypoints)
            y_avg = sum(kp[1] for kp in self.keypoints) / len(self.keypoints)
            return (x_avg, y_avg)
        else:
            raise ValueError("No valid detection data found")
    
    def get_mask_area(self) -> float:
        """Get area of segmentation mask in pixels"""
        if self.segmentation_mask is not None:
            return float(np.sum(self.segmentation_mask))
        return 0.0
    
    def get_mask_bbox(self) -> Optional[BoundingBox]:
        """Get bounding box from segmentation mask"""
        if self.segmentation_mask is not None:
            y_coords, x_coords = np.where(self.segmentation_mask)
            if len(x_coords) > 0:
                x_min, x_max = np.min(x_coords), np.max(x_coords)
                y_min, y_max = np.min(y_coords), np.max(y_coords)
                return BoundingBox.from_xyxy(float(x_min), float(y_min), 
                                           float(x_max), float(y_max))
        return None
    
    def validate(self) -> bool:
        """Validate detection result consistency"""
        # Check that appropriate data is present for detection type
        if self.detection_type == DetectionType.BOUNDING_BOX:
            return self.bounding_box is not None
        elif self.detection_type == DetectionType.SEGMENTATION:
            return self.segmentation_mask is not None
        elif self.detection_type == DetectionType.KEYPOINTS:
            return self.keypoints is not None and len(self.keypoints) > 0
        return False


@dataclass
class DetectionSet:
    """Collection of detections from a single image"""
    image_id: str
    detections: List[DetectionResult]
    processing_time_ms: float
    model_name: str
    model_version: str
    timestamp: datetime = None
    
    # Image metadata
    image_shape: Optional[Tuple[int, int, int]] = None  # (H, W, C)
    confidence_threshold: float = 0.0
    nms_threshold: float = 0.0
    
    def __post_init__(self):
        if self.timestamp is None:
            self.timestamp = datetime.now()
    
    def filter_by_confidence(self, threshold: float) -> 'DetectionSet':
        """Return new DetectionSet with detections above confidence threshold"""
        filtered_detections = [
            det for det in self.detections 
            if det.confidence >= threshold
        ]
        
        return DetectionSet(
            image_id=self.image_id,
            detections=filtered_detections,
            processing_time_ms=self.processing_time_ms,
            model_name=self.model_name,
            model_version=self.model_version,
            timestamp=self.timestamp,
            image_shape=self.image_shape,
            confidence_threshold=threshold,
            nms_threshold=self.nms_threshold
        )
    
    def filter_by_class(self, class_ids: List[int]) -> 'DetectionSet':
        """Return new DetectionSet with only specified classes"""
        filtered_detections = [
            det for det in self.detections 
            if det.class_id in class_ids
        ]
        
        return DetectionSet(
            image_id=self.image_id,
            detections=filtered_detections,
            processing_time_ms=self.processing_time_ms,
            model_name=self.model_name,
            model_version=self.model_version,
            timestamp=self.timestamp,
            image_shape=self.image_shape,
            confidence_threshold=self.confidence_threshold,
            nms_threshold=self.nms_threshold
        )
    
    def get_detections_by_type(self, detection_type: DetectionType) -> List[DetectionResult]:
        """Get all detections of a specific type"""
        return [det for det in self.detections if det.detection_type == detection_type]
    
    def get_highest_confidence_detection(self) -> Optional[DetectionResult]:
        """Get detection with highest confidence score"""
        if not self.detections:
            return None
        return max(self.detections, key=lambda det: det.confidence)
    
    def sort_by_confidence(self, descending: bool = True) -> None:
        """Sort detections by confidence score"""
        self.detections.sort(key=lambda det: det.confidence, reverse=descending)
    
    def sort_by_area(self, descending: bool = True) -> None:
        """Sort detections by bounding box area"""
        def get_area(det: DetectionResult) -> float:
            if det.bounding_box:
                return det.bounding_box.area
            elif det.segmentation_mask is not None:
                return det.get_mask_area()
            return 0.0
        
        self.detections.sort(key=get_area, reverse=descending)
    
    def get_statistics(self) -> Dict[str, Any]:
        """Get statistics about the detection set"""
        if not self.detections:
            return {
                "total_detections": 0,
                "avg_confidence": 0.0,
                "class_distribution": {},
                "detection_types": []
            }
        
        # Calculate statistics
        confidences = [det.confidence for det in self.detections]
        class_ids = [det.class_id for det in self.detections]
        detection_types = [det.detection_type.value for det in self.detections]
        
        # Class distribution
        from collections import Counter
        class_distribution = dict(Counter(class_ids))
        type_distribution = dict(Counter(detection_types))
        
        return {
            "total_detections": len(self.detections),
            "avg_confidence": float(np.mean(confidences)),
            "max_confidence": float(np.max(confidences)),
            "min_confidence": float(np.min(confidences)),
            "class_distribution": class_distribution,
            "detection_types": list(type_distribution.keys()),
            "type_distribution": type_distribution,
            "processing_time_ms": self.processing_time_ms
        }


# COCO class names for reference
COCO_CLASSES = {
    0: 'person', 1: 'bicycle', 2: 'car', 3: 'motorcycle', 4: 'airplane', 5: 'bus',
    6: 'train', 7: 'truck', 8: 'boat', 9: 'traffic light', 10: 'fire hydrant',
    11: 'stop sign', 12: 'parking meter', 13: 'bench', 14: 'bird', 15: 'cat',
    16: 'dog', 17: 'horse', 18: 'sheep', 19: 'cow', 20: 'elephant', 21: 'bear',
    22: 'zebra', 23: 'giraffe', 24: 'backpack', 25: 'umbrella', 26: 'handbag',
    27: 'tie', 28: 'suitcase', 29: 'frisbee', 30: 'skis', 31: 'snowboard',
    32: 'sports ball', 33: 'kite', 34: 'baseball bat', 35: 'baseball glove',
    36: 'skateboard', 37: 'surfboard', 38: 'tennis racket', 39: 'bottle',
    40: 'wine glass', 41: 'cup', 42: 'fork', 43: 'knife', 44: 'spoon', 45: 'bowl',
    46: 'banana', 47: 'apple', 48: 'sandwich', 49: 'orange', 50: 'broccoli',
    51: 'carrot', 52: 'hot dog', 53: 'pizza', 54: 'donut', 55: 'cake',
    56: 'chair', 57: 'couch', 58: 'potted plant', 59: 'bed', 60: 'dining table',
    61: 'toilet', 62: 'tv', 63: 'laptop', 64: 'mouse', 65: 'remote', 66: 'keyboard',
    67: 'cell phone', 68: 'microwave', 69: 'oven', 70: 'toaster', 71: 'sink',
    72: 'refrigerator', 73: 'book', 74: 'clock', 75: 'vase', 76: 'scissors',
    77: 'teddy bear', 78: 'hair drier', 79: 'toothbrush'
}


def get_class_name(class_id: int) -> str:
    """Get COCO class name for given class ID"""
    return COCO_CLASSES.get(class_id, f"unknown_{class_id}")


def create_detection_result(class_id: int, 
                          confidence: float,
                          detection_type: DetectionType,
                          detection_id: Optional[str] = None,
                          **kwargs) -> DetectionResult:
    """Helper function to create detection result with proper class name"""
    if detection_id is None:
        detection_id = f"det_{class_id}_{int(datetime.now().timestamp() * 1000)}"
    
    return DetectionResult(
        detection_id=detection_id,
        class_id=class_id,
        class_name=get_class_name(class_id),
        confidence=confidence,
        detection_type=detection_type,
        **kwargs
    )