from dataclasses import dataclass
from typing import Optional, Dict, Any
import numpy as np
from datetime import datetime


@dataclass
class StereoImagePair:
    """Standard stereo image pair with metadata"""
    left_image: np.ndarray          # Shape: (H, W, 3), dtype: uint8
    right_image: np.ndarray         # Shape: (H, W, 3), dtype: uint8
    timestamp: datetime
    image_id: str
    metadata: Dict[str, Any] = None
    
    def validate(self) -> bool:
        """Validate image pair consistency"""
        return (self.left_image.shape == self.right_image.shape and
                len(self.left_image.shape) == 3)


@dataclass
class CalibratedImagePair(StereoImagePair):
    """Stereo pair with calibration applied"""
    camera_matrix_left: np.ndarray = None   # Shape: (3, 3)
    camera_matrix_right: np.ndarray = None  # Shape: (3, 3)
    distortion_left: np.ndarray = None      # Shape: (5,) or (8,)
    distortion_right: np.ndarray = None     # Shape: (5,) or (8,)
    rotation_matrix: np.ndarray = None      # Shape: (3, 3)
    translation_vector: np.ndarray = None   # Shape: (3,)
    essential_matrix: np.ndarray = None     # Shape: (3, 3)
    fundamental_matrix: np.ndarray = None   # Shape: (3, 3)