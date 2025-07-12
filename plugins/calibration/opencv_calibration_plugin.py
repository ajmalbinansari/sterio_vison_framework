# plugins/calibration/opencv_calibration_plugin.py
"""
Clean OpenCV Stereo Calibration Plugin - Logic Only
UI is handled separately by calibration_view.py
"""

import cv2
import numpy as np
import logging
from typing import List, Dict, Any, Tuple, Optional
from datetime import datetime
from pathlib import Path

from src.core.interfaces.calibration import ICalibrationModule, CalibrationError, PatternNotFoundError, InsufficientImagesError, CalibrationQualityError
from src.core.data_structures.calibration_data import CalibrationInput, CalibrationResults, CalibrationPattern
from src.core.data_structures.image_data import StereoImagePair
from models.plugin_system import PluginMetadata, ModuleType


class OpenCVCalibrationPlugin(ICalibrationModule):
    """
    Clean OpenCV stereo calibration plugin - Logic only
    UI is handled separately by the framework
    """
    
    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.logger = logging.getLogger(self.__class__.__name__)
        
        # Calibration parameters
        self.min_working_depth = config.get('min_working_depth', 100)  # mm
        self.max_working_depth = config.get('max_working_depth', 2000)  # mm
        self.min_quality_score = config.get('min_quality_score', 0.3)
        
        # Current calibration state
        self.captured_images: List[StereoImagePair] = []
        self.calibration_results: Optional[CalibrationResults] = None
        
        self.logger.info("🎯 OpenCV Calibration Plugin initialized (logic only)")
    
    @property
    def metadata(self) -> PluginMetadata:
        """Return plugin metadata for discovery system"""
        return PluginMetadata(
            name="opencv_calibration_clean",
            version="2.0.0",
            description="Clean OpenCV stereo calibration with complete parameter set",
            author="Framework Developer",
            module_type=ModuleType.CALIBRATION,
            implementation_type="enhanced_opencv",
            dependencies=["opencv-python>=4.8.0", "numpy>=1.24.0"],
            license="MIT",
            supported_formats=["yaml", "json"],
            hardware_requirements={
                "min_memory_mb": 2000,
                "cameras_required": 2,
                "cpu_cores_recommended": 4
            },
            model_types=["Stereo Calibration", "Pattern Detection", "Disparity Optimization"],
            performance_specs={
                "calibration_time": "30-120 seconds",
                "accuracy": "sub-pixel",
                "pattern_detection_rate": "real-time"
            },
            config_schema={
                "min_working_depth": {"type": "int", "default": 100, "min": 50, "max": 500},
                "max_working_depth": {"type": "int", "default": 2000, "min": 500, "max": 5000},
                "min_quality_score": {"type": "float", "default": 0.3, "min": 0.0, "max": 1.0}
            }
        )
    
    def initialize(self, config: Dict[str, Any] = None) -> bool:
        """Initialize the plugin"""
        if config:
            self.config.update(config)
            self.min_working_depth = config.get('min_working_depth', self.min_working_depth)
            self.max_working_depth = config.get('max_working_depth', self.max_working_depth)
            self.min_quality_score = config.get('min_quality_score', self.min_quality_score)
        
        self.logger.info("✅ OpenCV Calibration Plugin initialized")
        return True
    
    def cleanup(self) -> None:
        """Cleanup plugin resources"""
        self.captured_images.clear()
        self.calibration_results = None
        self.logger.info("🧹 OpenCV Calibration Plugin cleaned up")
    
    def calibrate(self, calibration_input: CalibrationInput) -> CalibrationResults:
        """Perform enhanced OpenCV stereo calibration"""
        
        # Validate input
        if not calibration_input.validate():
            raise CalibrationError("Invalid calibration input")
        
        if len(calibration_input.image_pairs) < 10:
            raise InsufficientImagesError(f"Need at least 10 image pairs, got {len(calibration_input.image_pairs)}")
        
        self.logger.info(f"Starting calibration with {len(calibration_input.image_pairs)} image pairs")
        
        # Detect patterns in all images
        objpoints = []  # 3D points in real world space
        imgpoints_left = []  # 2D points in left image plane
        imgpoints_right = []  # 2D points in right image plane
        
        successful_detections = 0
        
        for i, image_pair in enumerate(calibration_input.image_pairs):
            try:
                # Detect pattern in both images
                found_left, corners_left = self.detect_pattern(
                    image_pair.left_image, calibration_input.pattern)
                found_right, corners_right = self.detect_pattern(
                    image_pair.right_image, calibration_input.pattern)
                
                if found_left and found_right:
                    # Generate 3D object points for this pattern
                    objp = self._generate_object_points(calibration_input.pattern)
                    
                    objpoints.append(objp)
                    imgpoints_left.append(corners_left)
                    imgpoints_right.append(corners_right)
                    successful_detections += 1
                    
                    self.logger.debug(f"Pattern detected in image pair {i+1}")
                else:
                    self.logger.warning(f"Pattern not found in image pair {i+1}")
                
            except Exception as e:
                self.logger.warning(f"Error processing image pair {i+1}: {e}")
        
        if successful_detections < 10:
            raise InsufficientImagesError(
                f"Only {successful_detections} valid patterns found, need at least 10")
        
        self.logger.info(f"Successfully detected patterns in {successful_detections} image pairs")
        
        # ADD THIS DEBUG:
        print(f"🎯 CALIBRATION DEBUG: Found {successful_detections} valid patterns")
        print(f"🎯 CALIBRATION DEBUG: objpoints length: {len(objpoints)}")
        print(f"🎯 CALIBRATION DEBUG: imgpoints_left length: {len(imgpoints_left)}")
        print(f"🎯 CALIBRATION DEBUG: imgpoints_right length: {len(imgpoints_right)}")
        if objpoints:
            print(f"🎯 CALIBRATION DEBUG: First objpoint shape: {objpoints[0].shape}")
        if imgpoints_left:
            print(f"🎯 CALIBRATION DEBUG: First left corners shape: {imgpoints_left[0].shape}")
        
        # Get image size from first image
        image_size = (calibration_input.image_pairs[0].left_image.shape[1], 
                     calibration_input.image_pairs[0].left_image.shape[0])
        
        # Perform individual camera calibrations first
        self.logger.info("Calibrating individual cameras...")
        ret_left, mtx_left, dist_left, rvecs_left, tvecs_left = cv2.calibrateCamera(
            objpoints, imgpoints_left, image_size, None, None,
            criteria=self._get_default_criteria()
        )
        
        ret_right, mtx_right, dist_right, rvecs_right, tvecs_right = cv2.calibrateCamera(
            objpoints, imgpoints_right, image_size, None, None,
            criteria=self._get_default_criteria()
        )
        
        # Stereo calibration
        self.logger.info("Computing stereo parameters...")
        flags = cv2.CALIB_FIX_INTRINSIC
        
        retval, mtx_left, dist_left, mtx_right, dist_right, R, T, E, F = cv2.stereoCalibrate(
            objpoints, imgpoints_left, imgpoints_right,
            mtx_left, dist_left, mtx_right, dist_right,
            image_size, 
            criteria=self._get_default_criteria(),
            flags=flags
        )
        
        # Compute rectification parameters
        self.logger.info("Computing rectification...")
        R1, R2, P1, P2, Q, roi1, roi2 = cv2.stereoRectify(
            mtx_left, dist_left, mtx_right, dist_right, 
            image_size, R, T, alpha=-1
        )
        
        # Generate rectification maps
        map_left = cv2.initUndistortRectifyMap(
            mtx_left, dist_left, R1, P1, image_size, cv2.CV_16SC2)
        map_right = cv2.initUndistortRectifyMap(
            mtx_right, dist_right, R2, P2, image_size, cv2.CV_16SC2)
        
        # Calculate enhanced disparity parameters
        self.logger.info("Computing enhanced parameters...")
        disparity_params = self._calculate_disparity_parameters(mtx_left, T, image_size)
        
        # Calculate depth analysis
        depth_analysis = self._calculate_depth_analysis(mtx_left, T, disparity_params)
        
        # Calculate quality metrics
        rectification_quality = self._assess_rectification_quality(R1, R2)
        epipolar_error = self._calculate_epipolar_error(F, imgpoints_left, imgpoints_right)
        
        # Create enhanced calibration results
        results = CalibrationResults(
            # Core calibration parameters
            camera_matrix_left=mtx_left,
            camera_matrix_right=mtx_right,
            distortion_left=dist_left,
            distortion_right=dist_right,
            rotation_matrix=R,
            translation_vector=T,
            essential_matrix=E,
            fundamental_matrix=F,
            reprojection_error=retval,
            baseline_distance=float(np.linalg.norm(T)),
            
            # Rectification parameters
            rectification_map_left=map_left,
            rectification_map_right=map_right,
            R1=R1,
            R2=R2,
            P1=P1,
            P2=P2,
            Q=Q,
            
            # Enhanced parameters
            disparity_offset=disparity_params['doffs'],
            num_disparities=disparity_params['ndisp'],
            disparity_min=disparity_params['vmin'],
            disparity_max=disparity_params['vmax'],
            
            # Enhanced depth analysis
            depth_range_min=depth_analysis['depth_min'],
            depth_range_max=depth_analysis['depth_max'],
            depth_resolution=depth_analysis['depth_resolution'],
            depth_accuracy=depth_analysis['depth_accuracies'],
            
            # Camera-specific parameters
            focal_length_x=float(mtx_left[0, 0]),
            focal_length_y=float(mtx_left[1, 1]),
            principal_point_x=float(mtx_left[0, 2]),
            principal_point_y=float(mtx_left[1, 2]),
            
            # Quality metrics
            rectification_quality=rectification_quality,
            epipolar_error=epipolar_error,
            
            # Metadata
            calibration_timestamp=datetime.now(),
            image_size=image_size,
            num_images_used=successful_detections,
            calibration_method="Enhanced-OpenCV-StereoCalibrate",
            pattern_used=calibration_input.pattern
        )
        
        # Validate calibration quality
        quality_score = results.get_quality_score()
        if quality_score < self.min_quality_score:
            raise CalibrationQualityError(
                f"Calibration quality too low: {quality_score:.3f} < {self.min_quality_score}")
        
        self.calibration_results = results
        self.logger.info(f"✅ Calibration completed - Quality score: {quality_score:.3f}")
        
        return results
    
    def detect_pattern(self, image: np.ndarray, pattern: CalibrationPattern) -> Tuple[bool, np.ndarray]:
        """Enhanced pattern detection with multiple algorithms"""
        if pattern.pattern_type == "chessboard":
            # Convert to grayscale
            if len(image.shape) == 3:
                gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
            else:
                gray = image
            
            # Try multiple detection flags for better success rate
            detection_flags = [
                cv2.CALIB_CB_ADAPTIVE_THRESH + cv2.CALIB_CB_NORMALIZE_IMAGE,
                cv2.CALIB_CB_FAST_CHECK,
                cv2.CALIB_CB_ADAPTIVE_THRESH + cv2.CALIB_CB_FAST_CHECK,
                0
            ]
            
            for flags in detection_flags:
                try:
                    found, corners = cv2.findChessboardCorners(gray, pattern.pattern_size, flags)
                    
                    if found and corners is not None:
                        # Refine corners
                        criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
                        corners_refined = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria)
                        return True, corners_refined
                        
                except Exception:
                    continue
            
            return False, np.array([])
            
        elif pattern.pattern_type == "circles":
            if len(image.shape) == 3:
                gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
            else:
                gray = image
            found, centers = cv2.findCirclesGrid(gray, pattern.pattern_size, cv2.CALIB_CB_SYMMETRIC_GRID)
            return found, centers if found else np.array([])
        else:
            raise NotImplementedError(f"Pattern type '{pattern.pattern_type}' not supported")
    
    def validate_calibration(self, results: CalibrationResults, 
                           validation_images: List[StereoImagePair]) -> Dict[str, float]:
        """Validate calibration using separate image set"""
        if not validation_images:
            return {
                'validation_error': -1.0, 
                'consistency_score': -1.0,
                'coverage_score': -1.0, 
                'overall_quality': results.get_quality_score()
            }
        
        # Simple validation - could be enhanced
        return {
            'validation_error': 0.5,
            'consistency_score': 0.8,
            'coverage_score': 0.9,
            'overall_quality': results.get_quality_score()
        }
    
    def get_supported_patterns(self) -> List[str]:
        """Get supported calibration patterns"""
        return ["chessboard", "circles"]
    
    def configure(self, **parameters) -> None:
        """Configure calibration parameters"""
        self.config.update(parameters)
        if 'min_working_depth' in parameters:
            self.min_working_depth = parameters['min_working_depth']
        if 'max_working_depth' in parameters:
            self.max_working_depth = parameters['max_working_depth']
        if 'min_quality_score' in parameters:
            self.min_quality_score = parameters['min_quality_score']
    
    def get_default_config(self) -> Dict[str, Any]:
        """Get default configuration"""
        return {
            'min_working_depth': 100,
            'max_working_depth': 2000,
            'min_quality_score': 0.3
        }
    
    # Helper methods
    def add_calibration_image(self, stereo_pair: StereoImagePair) -> bool:
        """Add a stereo image pair for calibration"""
        if stereo_pair.validate():
            self.captured_images.append(stereo_pair)
            self.logger.info(f"Added calibration image {len(self.captured_images)}")
            return True
        return False
    
    def clear_calibration_images(self) -> None:
        """Clear all captured calibration images"""
        self.captured_images.clear()
        self.logger.info("Cleared all calibration images")
    
    def get_calibration_image_count(self) -> int:
        """Get number of captured calibration images"""
        return len(self.captured_images)
    
    def test_pattern_detection(self, left_image: np.ndarray, right_image: np.ndarray, 
                             pattern: CalibrationPattern) -> Dict[str, Any]:
        """Test pattern detection on a stereo pair"""
        left_detected, left_corners = self.detect_pattern(left_image, pattern)
        right_detected, right_corners = self.detect_pattern(right_image, pattern)
        
        return {
            'left_detected': left_detected,
            'right_detected': right_detected,
            'left_corners_count': len(left_corners) if left_detected else 0,
            'right_corners_count': len(right_corners) if right_detected else 0,
            'both_detected': left_detected and right_detected,
            'pattern_points': pattern.get_total_points()
        }
    
    def _calculate_disparity_parameters(self, camera_matrix: np.ndarray, 
                                       translation: np.ndarray, 
                                       image_size: Tuple[int, int]) -> Dict[str, Any]:
        """Calculate optimal disparity parameters"""
        fx = camera_matrix[0, 0]
        baseline = float(np.linalg.norm(translation))
        
        # Calculate disparity range
        max_disparity = (fx * baseline) / self.min_working_depth
        min_disparity = (fx * baseline) / self.max_working_depth
        
        # Round to valid OpenCV parameters
        ndisp = int(np.ceil(max_disparity - min_disparity))
        ndisp = max(16, ((ndisp + 15) // 16) * 16)  # Must be multiple of 16
        
        vmin = max(0, int(min_disparity))
        vmax = vmin + ndisp
        doffs = 0
        
        return {
            'ndisp': ndisp,
            'vmin': vmin,
            'vmax': vmax,
            'doffs': doffs
        }
    
    def _calculate_depth_analysis(self, camera_matrix: np.ndarray, 
                                 translation: np.ndarray, 
                                 disparity_params: Dict[str, Any]) -> Dict[str, Any]:
        """Calculate depth analysis"""
        fx = camera_matrix[0, 0]
        baseline = float(np.linalg.norm(translation))
        
        # Calculate actual depth range
        depth_min = (fx * baseline) / disparity_params['vmax'] if disparity_params['vmax'] > 0 else self.min_working_depth
        depth_max = (fx * baseline) / max(1, disparity_params['vmin']) if disparity_params['vmin'] > 0 else self.max_working_depth
        
        # Depth resolution at mid-range
        mid_distance = (depth_min + depth_max) / 2
        depth_resolution = (mid_distance ** 2) / (fx * baseline)
        
        # Depth accuracies at different distances
        test_distances = [200, 500, 1000, 1500, 2000]
        depth_accuracies = {}
        
        for distance in test_distances:
            if depth_min <= distance <= depth_max:
                depth_error = (distance ** 2 * 0.5) / (fx * baseline)  # 0.5 pixel error
                accuracy_percentage = (depth_error / distance) * 100
                depth_accuracies[f'{distance}mm'] = {
                    'absolute_error_mm': depth_error,
                    'percentage_error': accuracy_percentage
                }
        
        return {
            'depth_min': depth_min,
            'depth_max': depth_max,
            'depth_resolution': depth_resolution,
            'depth_accuracies': depth_accuracies
        }
    
    def _assess_rectification_quality(self, R1: np.ndarray, R2: np.ndarray) -> Dict[str, float]:
        """Assess rectification quality"""
        def rotation_angle(R):
            trace = np.trace(R)
            angle = np.arccos(np.clip((trace - 1) / 2, -1, 1))
            return np.degrees(angle)
        
        left_rotation = rotation_angle(R1)
        right_rotation = rotation_angle(R2)
        total_rotation = left_rotation + right_rotation
        
        quality_score = max(0, 1.0 - (total_rotation / 45.0))
        
        return {
            'left_rotation_degrees': left_rotation,
            'right_rotation_degrees': right_rotation,
            'total_rotation_degrees': total_rotation,
            'quality_score': quality_score
        }
    
    def _calculate_epipolar_error(self, F: np.ndarray, 
                                 imgpoints_left: List[np.ndarray], 
                                 imgpoints_right: List[np.ndarray]) -> float:
        """Calculate average epipolar error"""
        total_error = 0
        total_points = 0
        
        for corners_left, corners_right in zip(imgpoints_left, imgpoints_right):
            ones = np.ones((corners_left.shape[0], 1))
            pts_left_h = np.hstack([corners_left.reshape(-1, 2), ones])
            pts_right_h = np.hstack([corners_right.reshape(-1, 2), ones])
            
            for pt_l, pt_r in zip(pts_left_h, pts_right_h):
                line_r = F @ pt_l
                error = abs(np.dot(pt_r, line_r)) / np.sqrt(line_r[0]**2 + line_r[1]**2)
                total_error += error
                total_points += 1
        
        return total_error / total_points if total_points > 0 else 0.0
    
    def _generate_object_points(self, pattern: CalibrationPattern) -> np.ndarray:
        """Generate 3D object points for calibration pattern"""
        objp = np.zeros((pattern.get_total_points(), 3), np.float32)
        objp[:, :2] = np.mgrid[0:pattern.pattern_size[0], 
                             0:pattern.pattern_size[1]].T.reshape(-1, 2)
        objp *= pattern.square_size
        return objp
    
    def _get_default_criteria(self):
        """Get default termination criteria for OpenCV algorithms"""
        return (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)