# src/core/interfaces/stereo_vision.py

from abc import ABC, abstractmethod
from typing import Dict, Any, Tuple, Optional, List
import numpy as np
from datetime import datetime

from ..data_structures.image_data import StereoImagePair, CalibratedImagePair
from ..data_structures.coordinate_data import Point3D
from ..exceptions.base_exceptions import StereoFrameworkError


class StereoVisionError(StereoFrameworkError):
    """Base exception for stereo vision errors"""
    pass


class CalibrationError(StereoVisionError):
    """Errors during stereo calibration"""
    pass


class ProcessingError(StereoVisionError):
    """Errors during stereo processing"""
    pass


class InvalidDisparityError(StereoVisionError):
    """Errors with invalid disparity values"""
    pass


class IStereoVisionProcessor(ABC):
    """Interface for stereo vision processing modules"""
    
    @abstractmethod
    def __init__(self, config: Dict[str, Any]):
        """
        Initialize stereo vision processor
        
        Args:
            config: Configuration dictionary containing:
                - algorithm: str (SGBM, BM, etc.)
                - block_size: int
                - num_disparities: int
                - min_disparity: int
                - speckle_filter: bool
                - uniqueness_ratio: int
                - Other algorithm-specific parameters
        """
        pass
    
    @abstractmethod
    def calibrate_cameras(self, 
                         calibration_images: List[StereoImagePair],
                         chessboard_size: Tuple[int, int],
                         square_size: float) -> bool:
        """
        Calibrate stereo camera setup
        
        Args:
            calibration_images: List of stereo image pairs with chessboard
            chessboard_size: (cols, rows) of chessboard corners
            square_size: Physical size of chessboard squares in mm
            
        Returns:
            bool: True if calibration successful
            
        Raises:
            CalibrationError: If calibration fails
        """
        pass
    
    @abstractmethod
    def load_calibration(self, calibration_file: str) -> bool:
        """
        Load existing calibration parameters
        
        Args:
            calibration_file: Path to calibration data file
            
        Returns:
            bool: True if calibration loaded successfully
        """
        pass
    
    @abstractmethod
    def save_calibration(self, output_file: str) -> bool:
        """
        Save current calibration parameters
        
        Args:
            output_file: Path to save calibration data
            
        Returns:
            bool: True if calibration saved successfully
        """
        pass
    
    @abstractmethod
    def rectify_images(self, image_pair: StereoImagePair) -> CalibratedImagePair:
        """
        Rectify stereo image pair using calibration
        
        Args:
            image_pair: Raw stereo image pair
            
        Returns:
            CalibratedImagePair: Rectified images with calibration data
            
        Raises:
            CalibrationError: If cameras not calibrated
            ProcessingError: If rectification fails
        """
        pass
    
    @abstractmethod
    def compute_disparity(self, rectified_pair: CalibratedImagePair) -> np.ndarray:
        """
        Compute disparity map from rectified stereo pair
        
        Args:
            rectified_pair: Rectified and calibrated image pair
            
        Returns:
            np.ndarray: Disparity map, shape (H, W), dtype: float32
                       Values represent pixel disparity (left - right)
                       Invalid disparities marked as -1 or np.inf
                       
        Raises:
            ProcessingError: If disparity computation fails
        """
        pass
    
    @abstractmethod
    def generate_point_cloud(self, 
                           disparity: np.ndarray,
                           calibrated_pair: CalibratedImagePair,
                           color_image: Optional[np.ndarray] = None) -> np.ndarray:
        """
        Generate 3D point cloud from disparity map
        
        Args:
            disparity: Disparity map from compute_disparity()
            calibrated_pair: Calibrated image pair for reference
            color_image: Optional RGB image for colored point cloud
            
        Returns:
            np.ndarray: Point cloud, shape (N, 3) or (N, 6) if colored
                       Format: [x, y, z] or [x, y, z, r, g, b]
                       Coordinates in camera coordinate system (mm)
                       
        Raises:
            ProcessingError: If point cloud generation fails
        """
        pass
    
    @abstractmethod
    def pixel_to_3d(self, 
                    u: float, v: float, 
                    disparity_value: float,
                    calibrated_pair: CalibratedImagePair) -> Point3D:
        """
        Convert 2D pixel coordinates to 3D world coordinates
        
        Args:
            u, v: Pixel coordinates in left image
            disparity_value: Disparity value at (u, v)
            calibrated_pair: Calibration data
            
        Returns:
            Point3D: 3D coordinates in camera coordinate system
            
        Raises:
            InvalidDisparityError: If disparity_value is invalid
            ProcessingError: If 3D calculation fails
        """
        pass
    
    @property
    @abstractmethod
    def is_calibrated(self) -> bool:
        """Check if cameras are calibrated"""
        pass
    
    @property
    @abstractmethod
    def baseline_distance(self) -> float:
        """Get baseline distance between cameras in mm"""
        pass
    
    @abstractmethod
    def get_calibration_quality_metrics(self) -> Dict[str, float]:
        """
        Get calibration quality metrics
        
        Returns:
            Dict containing:
                - reprojection_error: RMS reprojection error in pixels
                - calibration_score: Overall quality score (0-1)
                - baseline_accuracy: Baseline measurement confidence (0-1)
        """
        pass
    
    # Optional: Progress callback for UI integration (following calibration pattern)
    def set_progress_callback(self, callback) -> None:
        """Set callback for progress updates during processing"""
        self._progress_callback = callback
    
    def _report_progress(self, current: int, total: int, message: str) -> None:
        """Report progress if callback is set"""
        if hasattr(self, '_progress_callback') and self._progress_callback:
            self._progress_callback(current, total, message)