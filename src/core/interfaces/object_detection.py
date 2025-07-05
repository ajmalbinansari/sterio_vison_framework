# src/core/interfaces/object_detection.py

from abc import ABC, abstractmethod
from typing import Dict, Any, List, Optional
import numpy as np
from datetime import datetime

from ..data_structures.detection_data import DetectionSet, DetectionResult, DetectionType
from ..exceptions.base_exceptions import StereoFrameworkError


class DetectionError(StereoFrameworkError):
    """Errors during object detection"""
    pass


class ModelLoadError(DetectionError):
    """Errors loading detection models"""
    pass


class InferenceError(DetectionError):
    """Errors during model inference"""
    pass


class IObjectDetector(ABC):
    """Interface for object detection modules"""
    
    @abstractmethod
    def __init__(self, config: Dict[str, Any]):
        """
        Initialize object detector
        
        Args:
            config: Configuration dictionary containing:
                - model_path: str (path to model file)
                - model_type: str (YOLO, SSD, RCNN, etc.)
                - confidence_threshold: float (0.0-1.0)
                - nms_threshold: float (0.0-1.0)
                - target_classes: List[int] (class IDs to detect)
                - device: str (cpu, cuda, mps)
                - input_size: Tuple[int, int] (width, height)
                - batch_size: int
        """
        pass
    
    @abstractmethod
    def load_model(self, model_path: str) -> bool:
        """
        Load detection model from file
        
        Args:
            model_path: Path to model file
            
        Returns:
            bool: True if model loaded successfully
        """
        pass
    
    @abstractmethod
    def detect_objects(self, image: np.ndarray) -> DetectionSet:
        """
        Detect objects in a single image
        
        Args:
            image: Input image, shape (H, W, 3), dtype: uint8, RGB format
            
        Returns:
            DetectionSet: All detections found in the image
            
        Note:
            - Must handle image preprocessing internally
            - Must apply confidence and NMS thresholds
            - Must filter to target classes only
        """
        pass
    
    @abstractmethod
    def detect_batch(self, images: List[np.ndarray]) -> List[DetectionSet]:
        """
        Detect objects in multiple images (batch processing)
        
        Args:
            images: List of input images
            
        Returns:
            List[DetectionSet]: Detections for each image
        """
        pass
    
    @abstractmethod
    def set_confidence_threshold(self, threshold: float) -> None:
        """
        Update confidence threshold
        
        Args:
            threshold: New confidence threshold (0.0-1.0)
        """
        pass
    
    @abstractmethod
    def set_target_classes(self, class_ids: List[int]) -> None:
        """
        Update target class IDs to detect
        
        Args:
            class_ids: List of class IDs to detect
        """
        pass
    
    @property
    @abstractmethod
    def supported_detection_types(self) -> List[DetectionType]:
        """Get list of detection types this detector supports"""
        pass
    
    @property
    @abstractmethod
    def model_info(self) -> Dict[str, Any]:
        """
        Get model information
        
        Returns:
            Dict containing:
                - model_name: str
                - model_version: str
                - input_size: Tuple[int, int]
                - num_classes: int
                - detection_types: List[DetectionType]
        """
        pass
    
    @abstractmethod
    def get_performance_metrics(self) -> Dict[str, float]:
        """
        Get performance metrics
        
        Returns:
            Dict containing:
                - avg_inference_time_ms: Average inference time
                - fps: Frames per second capability
                - memory_usage_mb: Memory usage
                - gpu_utilization: GPU utilization percentage
        """
        pass
    
    @abstractmethod
    def warmup(self, num_iterations: int = 5) -> None:
        """
        Warm up the model for consistent performance measurement
        
        Args:
            num_iterations: Number of warmup iterations
        """
        pass


class IBoundingBoxDetector(IObjectDetector):
    """Interface for bounding box detection modules"""
    
    @abstractmethod
    def detect_objects(self, image: np.ndarray) -> DetectionSet:
        """
        Detect objects with bounding boxes
        
        Returns:
            DetectionSet: Detections with bounding_box field populated
        """
        pass


class ISegmentationDetector(IObjectDetector):
    """Interface for segmentation detection modules"""
    
    @abstractmethod
    def detect_objects(self, image: np.ndarray) -> DetectionSet:
        """
        Detect objects with segmentation masks
        
        Returns:
            DetectionSet: Detections with segmentation_mask field populated
        """
        pass
    
    @abstractmethod
    def get_mask_threshold(self) -> float:
        """Get current mask threshold for segmentation"""
        pass
    
    @abstractmethod
    def set_mask_threshold(self, threshold: float) -> None:
        """Set mask threshold for segmentation"""
        pass