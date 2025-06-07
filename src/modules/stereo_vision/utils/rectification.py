# src/modules/stereo_vision/utils/rectification.py

import cv2
import numpy as np
from typing import Tuple, Optional
import logging

logger = logging.getLogger(__name__)


class StereoRectification:
    """Utility class for stereo image rectification operations"""
    
    def __init__(self, camera_matrix_left: np.ndarray,
                 camera_matrix_right: np.ndarray,
                 distortion_left: np.ndarray,
                 distortion_right: np.ndarray,
                 rotation_matrix: np.ndarray,
                 translation_vector: np.ndarray,
                 image_size: Tuple[int, int]):
        """
        Initialize rectification with calibration parameters
        
        Args:
            camera_matrix_left: Left camera intrinsic matrix (3x3)
            camera_matrix_right: Right camera intrinsic matrix (3x3)
            distortion_left: Left camera distortion coefficients
            distortion_right: Right camera distortion coefficients
            rotation_matrix: Rotation matrix between cameras (3x3)
            translation_vector: Translation vector between cameras (3,)
            image_size: Image dimensions (width, height)
        """
        self.camera_matrix_left = camera_matrix_left
        self.camera_matrix_right = camera_matrix_right
        self.distortion_left = distortion_left
        self.distortion_right = distortion_right
        self.rotation_matrix = rotation_matrix
        self.translation_vector = translation_vector
        self.image_size = image_size
        
        # Computed rectification data
        self.R1 = None
        self.R2 = None
        self.P1 = None
        self.P2 = None
        self.Q = None
        self.map1_left = None
        self.map2_left = None
        self.map1_right = None
        self.map2_right = None
        
        self._compute_rectification()
    
    def _compute_rectification(self):
        """Compute rectification matrices and maps"""
        try:
            # Stereo rectification
            self.R1, self.R2, self.P1, self.P2, self.Q, validPixROI1, validPixROI2 = cv2.stereoRectify(
                self.camera_matrix_left, self.distortion_left,
                self.camera_matrix_right, self.distortion_right,
                self.image_size, self.rotation_matrix, self.translation_vector,
                alpha=0.0  # 0=only valid pixels, 1=all original pixels
            )
            
            # Compute rectification maps
            self.map1_left, self.map2_left = cv2.initUndistortRectifyMap(
                self.camera_matrix_left, self.distortion_left, 
                self.R1, self.P1, self.image_size, cv2.CV_16SC2
            )
            
            self.map1_right, self.map2_right = cv2.initUndistortRectifyMap(
                self.camera_matrix_right, self.distortion_right, 
                self.R2, self.P2, self.image_size, cv2.CV_16SC2
            )
            
            logger.info("Rectification matrices computed successfully")
            
        except Exception as e:
            logger.error(f"Failed to compute rectification: {e}")
            raise
    
    def rectify_image_pair(self, left_image: np.ndarray, right_image: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Rectify a stereo image pair
        
        Args:
            left_image: Left camera image
            right_image: Right camera image
            
        Returns:
            Tuple of rectified left and right images
        """
        if self.map1_left is None or self.map1_right is None:
            raise RuntimeError("Rectification not initialized")
        
        rectified_left = cv2.remap(left_image, self.map1_left, self.map2_left, cv2.INTER_LINEAR)
        rectified_right = cv2.remap(right_image, self.map1_right, self.map2_right, cv2.INTER_LINEAR)
        
        return rectified_left, rectified_right
    
    def get_disparity_to_depth_matrix(self) -> np.ndarray:
        """Get the Q matrix for converting disparity to depth"""
        return self.Q.copy() if self.Q is not None else None