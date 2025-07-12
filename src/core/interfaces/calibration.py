# src/core/interfaces/calibration.py
"""
Calibration Module Interface
Defines the abstract base class for all calibration modules
"""

from abc import ABC, abstractmethod
from typing import List, Dict, Any, Tuple, Optional
import numpy as np
from ..data_structures.calibration_data import CalibrationInput, CalibrationResults, CalibrationPattern
from ..data_structures.image_data import StereoImagePair
from ..exceptions.base_exceptions import StereoFrameworkError


class CalibrationError(StereoFrameworkError):
    """Base exception for calibration errors"""
    pass


class PatternNotFoundError(CalibrationError):
    """Raised when calibration pattern cannot be detected"""
    pass


class InsufficientImagesError(CalibrationError):
    """Raised when not enough valid calibration images are available"""
    pass


class CalibrationQualityError(CalibrationError):
    """Raised when calibration quality is too poor"""
    pass


class ICalibrationModule(ABC):
    """
    Abstract base class for all calibration modules
    Follows same pattern as DetectionModule and StereoModule
    """
    
    @abstractmethod
    def calibrate(self, calibration_input: CalibrationInput) -> CalibrationResults:
        """
        Perform stereo calibration
        
        Args:
            calibration_input: Standardized calibration input
            
        Returns:
            CalibrationResults: Standardized calibration output
            
        Raises:
            CalibrationError: If calibration fails
            InvalidInputError: If input validation fails
        """
        pass
    
    @abstractmethod
    def validate_calibration(self, 
                           results: CalibrationResults,
                           validation_images: List[StereoImagePair]) -> Dict[str, float]:
        """
        Validate calibration quality using separate image set
        
        Args:
            results: Calibration results to validate
            validation_images: Images not used in calibration
            
        Returns:
            Dict[str, float]: Validation metrics
        """
        pass
    
    @abstractmethod
    def detect_pattern(self, 
                      image: np.ndarray, 
                      pattern: CalibrationPattern) -> Tuple[bool, np.ndarray]:
        """
        Detect calibration pattern in image
        
        Args:
            image: Input image
            pattern: Pattern specification
            
        Returns:
            Tuple[bool, np.ndarray]: (success, corner_points)
        """
        pass
    
    @abstractmethod
    def get_supported_patterns(self) -> List[str]:
        """Get list of supported calibration patterns"""
        pass
    
    @abstractmethod
    def configure(self, **parameters) -> None:
        """Configure calibration algorithm parameters"""
        pass
    
    @abstractmethod
    def get_default_config(self) -> Dict[str, Any]:
        """Get default configuration for this calibration method"""
        pass
    
    # Optional: Progress callback for UI integration
    def set_progress_callback(self, callback) -> None:
        """Set callback for progress updates during calibration"""
        self._progress_callback = callback
    
    def _report_progress(self, current: int, total: int, message: str) -> None:
        """Report progress if callback is set"""
        if hasattr(self, '_progress_callback') and self._progress_callback:
            self._progress_callback(current, total, message)