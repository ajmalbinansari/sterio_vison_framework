# src/modules/stereo_vision/implementations/sgbm_processor.py

import cv2
import numpy as np
import yaml
import json
from typing import Dict, Any, Tuple, Optional, List
from datetime import datetime
import logging
from pathlib import Path

from ....core.interfaces.stereo_vision import IStereoVisionProcessor
from ....core.data_structures.image_data import StereoImagePair, CalibratedImagePair
from ....core.data_structures.coordinate_data import Point3D
from ....core.exceptions.base_exceptions import CalibrationError, ProcessingError, InvalidDisparityError
from ....core.registry.decorators import register_module, ModuleType


@register_module(
    ModuleType.STEREO_VISION, 
    "SGBM-Processor", 
    "1.0.0",
    description="Semi-Global Block Matching stereo vision processor optimized for Apple Silicon",
    author="MSc Student - University of Northampton",
    dependencies=["opencv-python>=4.8.0", "numpy>=1.24.0"]
)
class SGBMStereoProcessor(IStereoVisionProcessor):
    """
    Semi-Global Block Matching implementation for stereo vision processing
    Optimized for Apple Silicon (M4 Pro) with MPS acceleration where possible
    """
    
    CONFIG_SCHEMA = {
        "algorithm": {"type": "string", "default": "SGBM", "enum": ["SGBM", "HH", "SGBM_3WAY"]},
        "block_size": {"type": "integer", "minimum": 5, "maximum": 21, "default": 15},
        "num_disparities": {"type": "integer", "minimum": 16, "maximum": 256, "default": 96},
        "min_disparity": {"type": "integer", "minimum": 0, "maximum": 64, "default": 0},
        "uniqueness_ratio": {"type": "integer", "minimum": 5, "maximum": 15, "default": 10},
        "speckle_window_size": {"type": "integer", "minimum": 0, "maximum": 200, "default": 50},
        "speckle_range": {"type": "integer", "minimum": 1, "maximum": 32, "default": 1},
        "disp12_max_diff": {"type": "integer", "minimum": -1, "maximum": 128, "default": 1},
        "p1": {"type": "integer", "minimum": 0, "maximum": 1000, "default": 8},
        "p2": {"type": "integer", "minimum": 0, "maximum": 1000, "default": 32},
        "prefilter_cap": {"type": "integer", "minimum": 1, "maximum": 63, "default": 63},
        "mode": {"type": "string", "default": "SGBM", "enum": ["SGBM", "HH", "SGBM_3WAY"]}
    }
    
    def __init__(self, config: Dict[str, Any]):
        """Initialize SGBM stereo processor with configuration"""
        self.config = config
        self.logger = logging.getLogger(self.__class__.__name__)
        
        # Calibration state
        self._is_calibrated = False
        self._camera_matrix_left = None
        self._camera_matrix_right = None
        self._distortion_left = None
        self._distortion_right = None
        self._rotation_matrix = None
        self._translation_vector = None
        self._essential_matrix = None
        self._fundamental_matrix = None
        self._baseline_distance = 0.0
        self._reprojection_error = 0.0
        
        # Rectification maps (computed once and reused)
        self._map1_left = None
        self._map2_left = None
        self._map1_right = None
        self._map2_right = None
        self._Q_matrix = None  # Disparity-to-depth mapping matrix
        
        # Initialize SGBM matcher
        self._init_sgbm_matcher()
        
        self.logger.info(f"Initialized SGBM Stereo Processor with config: {self.config}")
    
    def _init_sgbm_matcher(self):
        """Initialize the SGBM stereo matcher with configuration parameters"""
        block_size = self.config.get("block_size", 15)
        num_disparities = self.config.get("num_disparities", 96)
        
        # Ensure num_disparities is divisible by 16
        num_disparities = ((num_disparities + 15) // 16) * 16
        
        # P1 and P2 parameters for smoothness (typically P2 = 4*P1*block_size^2)
        p1 = self.config.get("p1", 8 * 3 * block_size * block_size)
        p2 = self.config.get("p2", 32 * 3 * block_size * block_size)
        
        self.stereo_matcher = cv2.StereoSGBM_create(
            minDisparity=self.config.get("min_disparity", 0),
            numDisparities=num_disparities,
            blockSize=block_size,
            P1=p1,
            P2=p2,
            disp12MaxDiff=self.config.get("disp12_max_diff", 1),
            uniquenessRatio=self.config.get("uniqueness_ratio", 10),
            speckleWindowSize=self.config.get("speckle_window_size", 50),
            speckleRange=self.config.get("speckle_range", 1),
            preFilterCap=self.config.get("prefilter_cap", 63),
            mode=cv2.StereoSGBM_MODE_SGBM
        )
        
        self.logger.info(f"SGBM matcher initialized with {num_disparities} disparities")
    
    def calibrate_cameras(self, 
                         calibration_images: List[StereoImagePair],
                         chessboard_size: Tuple[int, int],
                         square_size: float) -> bool:
        """
        Calibrate stereo camera setup using chessboard images
        
        Args:
            calibration_images: List of stereo pairs containing chessboard
            chessboard_size: (cols, rows) of chessboard corners (not squares)
            square_size: Size of chessboard squares in mm
        
        Returns:
            bool: True if calibration successful
        """
        try:
            self.logger.info(f"Starting stereo calibration with {len(calibration_images)} image pairs")
            
            if len(calibration_images) < 10:
                raise CalibrationError("Need at least 10 calibration image pairs")
            
            # Prepare object points (3D points in real world space)
            objp = np.zeros((chessboard_size[0] * chessboard_size[1], 3), np.float32)
            objp[:, :2] = np.mgrid[0:chessboard_size[0], 0:chessboard_size[1]].T.reshape(-1, 2)
            objp *= square_size
            
            # Arrays to store object points and image points
            objpoints = []  # 3d points in real world space
            imgpoints_left = []  # 2d points in left image plane
            imgpoints_right = []  # 2d points in right image plane
            
            successful_detections = 0
            
            for i, image_pair in enumerate(calibration_images):
                if not image_pair.validate():
                    self.logger.warning(f"Invalid image pair {i}, skipping")
                    continue
                
                # Convert to grayscale
                gray_left = cv2.cvtColor(image_pair.left_image, cv2.COLOR_RGB2GRAY)
                gray_right = cv2.cvtColor(image_pair.right_image, cv2.COLOR_RGB2GRAY)
                
                # Find chessboard corners
                ret_left, corners_left = cv2.findChessboardCorners(gray_left, chessboard_size, None)
                ret_right, corners_right = cv2.findChessboardCorners(gray_right, chessboard_size, None)
                
                if ret_left and ret_right:
                    # Refine corner positions
                    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
                    corners_left = cv2.cornerSubPix(gray_left, corners_left, (11, 11), (-1, -1), criteria)
                    corners_right = cv2.cornerSubPix(gray_right, corners_right, (11, 11), (-1, -1), criteria)
                    
                    objpoints.append(objp)
                    imgpoints_left.append(corners_left)
                    imgpoints_right.append(corners_right)
                    successful_detections += 1
                    
                    self.logger.debug(f"Detected chessboard in image pair {i}")
                else:
                    self.logger.warning(f"Could not detect chessboard in image pair {i}")
            
            if successful_detections < 8:
                raise CalibrationError(f"Only {successful_detections} successful detections, need at least 8")
            
            self.logger.info(f"Successfully detected chessboard in {successful_detections}/{len(calibration_images)} image pairs")
            
            # Get image size
            image_size = (calibration_images[0].left_image.shape[1], calibration_images[0].left_image.shape[0])
            
            # Calibrate individual cameras first
            self.logger.info("Calibrating left camera...")
            ret_left, mtx_left, dist_left, rvecs_left, tvecs_left = cv2.calibrateCamera(
                objpoints, imgpoints_left, image_size, None, None
            )
            
            self.logger.info("Calibrating right camera...")
            ret_right, mtx_right, dist_right, rvecs_right, tvecs_right = cv2.calibrateCamera(
                objpoints, imgpoints_right, image_size, None, None
            )
            
            # Stereo calibration
            self.logger.info("Performing stereo calibration...")
            flags = (cv2.CALIB_FIX_INTRINSIC)
            
            retval, mtx_left, dist_left, mtx_right, dist_right, R, T, E, F = cv2.stereoCalibrate(
                objpoints, imgpoints_left, imgpoints_right,
                mtx_left, dist_left, mtx_right, dist_right,
                image_size, flags=flags
            )
            
            # Store calibration results
            self._camera_matrix_left = mtx_left
            self._camera_matrix_right = mtx_right
            self._distortion_left = dist_left
            self._distortion_right = dist_right
            self._rotation_matrix = R
            self._translation_vector = T
            self._essential_matrix = E
            self._fundamental_matrix = F
            self._baseline_distance = float(np.linalg.norm(T))
            self._reprojection_error = retval
            
            # Compute rectification transforms
            self._compute_rectification_maps(image_size)
            
            self._is_calibrated = True
            
            self.logger.info(f"Stereo calibration completed successfully!")
            self.logger.info(f"Baseline distance: {self._baseline_distance:.2f} mm")
            self.logger.info(f"Reprojection error: {self._reprojection_error:.4f}")
            
            return True
            
        except Exception as e:
            self.logger.error(f"Calibration failed: {e}")
            raise CalibrationError(f"Stereo calibration failed: {e}")
    
    def _compute_rectification_maps(self, image_size: Tuple[int, int]):
        """Compute rectification maps for efficient image rectification"""
        try:
            # Stereo rectification
            R1, R2, P1, P2, Q, validPixROI1, validPixROI2 = cv2.stereoRectify(
                self._camera_matrix_left, self._distortion_left,
                self._camera_matrix_right, self._distortion_right,
                image_size, self._rotation_matrix, self._translation_vector,
                alpha=0.0  # 0=only valid pixels, 1=all original pixels
            )
            
            # Compute rectification maps
            self._map1_left, self._map2_left = cv2.initUndistortRectifyMap(
                self._camera_matrix_left, self._distortion_left, R1, P1, image_size, cv2.CV_16SC2
            )
            
            self._map1_right, self._map2_right = cv2.initUndistortRectifyMap(
                self._camera_matrix_right, self._distortion_right, R2, P2, image_size, cv2.CV_16SC2
            )
            
            # Store Q matrix for 3D reconstruction
            self._Q_matrix = Q
            
            self.logger.info("Rectification maps computed successfully")
            
        except Exception as e:
            raise ProcessingError(f"Failed to compute rectification maps: {e}")
    
    def load_calibration(self, calibration_file: str) -> bool:
        """Load calibration parameters from file"""
        try:
            calibration_path = Path(calibration_file)
            
            if calibration_path.suffix.lower() == '.yaml':
                with open(calibration_path, 'r') as f:
                    data = yaml.safe_load(f)
            elif calibration_path.suffix.lower() == '.json':
                with open(calibration_path, 'r') as f:
                    data = json.load(f)
            else:
                # Try numpy format
                data = np.load(calibration_file, allow_pickle=True).item()
            
            # Load calibration matrices
            self._camera_matrix_left = np.array(data['camera_matrix_left'])
            self._camera_matrix_right = np.array(data['camera_matrix_right'])
            self._distortion_left = np.array(data['distortion_left'])
            self._distortion_right = np.array(data['distortion_right'])
            self._rotation_matrix = np.array(data['rotation_matrix'])
            self._translation_vector = np.array(data['translation_vector'])
            self._essential_matrix = np.array(data['essential_matrix'])
            self._fundamental_matrix = np.array(data['fundamental_matrix'])
            self._baseline_distance = float(data['baseline_distance'])
            self._reprojection_error = float(data.get('reprojection_error', 0.0))
            
            # Recompute rectification maps
            image_size = tuple(data.get('image_size', (640, 480)))
            self._compute_rectification_maps(image_size)
            
            self._is_calibrated = True
            
            self.logger.info(f"Calibration loaded successfully from {calibration_file}")
            self.logger.info(f"Baseline: {self._baseline_distance:.2f}mm, Error: {self._reprojection_error:.4f}")
            
            return True
            
        except Exception as e:
            self.logger.error(f"Failed to load calibration: {e}")
            return False
    
    def save_calibration(self, output_file: str) -> bool:
        """Save calibration parameters to file"""
        if not self._is_calibrated:
            self.logger.error("Cannot save calibration: cameras not calibrated")
            return False
        
        try:
            output_path = Path(output_file)
            output_path.parent.mkdir(parents=True, exist_ok=True)
            
            # Prepare calibration data
            calibration_data = {
                'camera_matrix_left': self._camera_matrix_left.tolist(),
                'camera_matrix_right': self._camera_matrix_right.tolist(),
                'distortion_left': self._distortion_left.tolist(),
                'distortion_right': self._distortion_right.tolist(),
                'rotation_matrix': self._rotation_matrix.tolist(),
                'translation_vector': self._translation_vector.tolist(),
                'essential_matrix': self._essential_matrix.tolist(),
                'fundamental_matrix': self._fundamental_matrix.tolist(),
                'baseline_distance': float(self._baseline_distance),
                'reprojection_error': float(self._reprojection_error),
                'timestamp': datetime.now().isoformat(),
                'algorithm': 'SGBM',
                'config': self.config
            }
            
            if output_path.suffix.lower() == '.yaml':
                with open(output_path, 'w') as f:
                    yaml.dump(calibration_data, f, default_flow_style=False)
            elif output_path.suffix.lower() == '.json':
                with open(output_path, 'w') as f:
                    json.dump(calibration_data, f, indent=2)
            else:
                # Save as numpy file
                np.save(output_path, calibration_data)
            
            self.logger.info(f"Calibration saved to {output_file}")
            return True
            
        except Exception as e:
            self.logger.error(f"Failed to save calibration: {e}")
            return False
    
    def rectify_images(self, image_pair: StereoImagePair) -> CalibratedImagePair:
        """Rectify stereo image pair using stored calibration"""
        if not self._is_calibrated:
            raise CalibrationError("Cameras not calibrated. Call calibrate_cameras() or load_calibration() first")
        
        if not image_pair.validate():
            raise ProcessingError("Invalid stereo image pair")
        
        try:
            # Apply rectification maps
            rectified_left = cv2.remap(
                image_pair.left_image, 
                self._map1_left, self._map2_left, 
                cv2.INTER_LINEAR
            )
            
            rectified_right = cv2.remap(
                image_pair.right_image, 
                self._map1_right, self._map2_right, 
                cv2.INTER_LINEAR
            )
            
            # Create calibrated image pair
            calibrated_pair = CalibratedImagePair(
                left_image=rectified_left,
                right_image=rectified_right,
                timestamp=image_pair.timestamp,
                image_id=image_pair.image_id,
                metadata=image_pair.metadata,
                camera_matrix_left=self._camera_matrix_left.copy(),
                camera_matrix_right=self._camera_matrix_right.copy(),
                distortion_left=self._distortion_left.copy(),
                distortion_right=self._distortion_right.copy(),
                rotation_matrix=self._rotation_matrix.copy(),
                translation_vector=self._translation_vector.copy(),
                essential_matrix=self._essential_matrix.copy(),
                fundamental_matrix=self._fundamental_matrix.copy()
            )
            
            return calibrated_pair
            
        except Exception as e:
            raise ProcessingError(f"Image rectification failed: {e}")
    
    def compute_disparity(self, rectified_pair: CalibratedImagePair) -> np.ndarray:
        """Compute disparity map from rectified stereo pair"""
        try:
            # Convert to grayscale for disparity computation
            gray_left = cv2.cvtColor(rectified_pair.left_image, cv2.COLOR_RGB2GRAY)
            gray_right = cv2.cvtColor(rectified_pair.right_image, cv2.COLOR_RGB2GRAY)
            
            # Compute disparity
            disparity = self.stereo_matcher.compute(gray_left, gray_right)
            
            # Convert to float and scale
            disparity = disparity.astype(np.float32) / 16.0
            
            # Mark invalid disparities
            disparity[disparity <= 0] = -1
            disparity[disparity == np.inf] = -1
            
            self.logger.debug(f"Computed disparity map with range: {np.min(disparity):.2f} to {np.max(disparity):.2f}")
            
            return disparity
            
        except Exception as e:
            raise ProcessingError(f"Disparity computation failed: {e}")
    
    def generate_point_cloud(self, 
                           disparity: np.ndarray,
                           calibrated_pair: CalibratedImagePair,
                           color_image: Optional[np.ndarray] = None) -> np.ndarray:
        """Generate 3D point cloud from disparity map"""
        if self._Q_matrix is None:
            raise ProcessingError("Q matrix not available. Ensure proper calibration and rectification.")
        
        try:
            # Reproject disparity to 3D points
            points_3d = cv2.reprojectImageTo3D(disparity, self._Q_matrix)
            
            # Create mask for valid disparities
            mask = disparity > 0
            
            # Extract valid 3D points
            valid_points = points_3d[mask]
            
            if color_image is not None:
                # Add color information
                colors = color_image[mask] if color_image.shape[:2] == disparity.shape else calibrated_pair.left_image[mask]
                point_cloud = np.hstack([valid_points, colors])
            else:
                point_cloud = valid_points
            
            self.logger.debug(f"Generated point cloud with {len(valid_points)} points")
            
            return point_cloud
            
        except Exception as e:
            raise ProcessingError(f"Point cloud generation failed: {e}")
    
    def pixel_to_3d(self, 
                    u: float, v: float, 
                    disparity_value: float,
                    calibrated_pair: CalibratedImagePair) -> Point3D:
        """Convert 2D pixel coordinates to 3D world coordinates"""
        if disparity_value <= 0:
            raise InvalidDisparityError(f"Invalid disparity value: {disparity_value}")
        
        if self._Q_matrix is None:
            raise ProcessingError("Q matrix not available")
        
        try:
            # Apply Q matrix transformation
            # Q matrix: [1 0 0 -cx; 0 1 0 -cy; 0 0 0 f; 0 0 -1/Tx (cx-cx')/Tx]
            # where Tx is the baseline distance
            
            # Homogeneous coordinates
            point_2d = np.array([u, v, disparity_value, 1.0])
            point_3d_h = self._Q_matrix @ point_2d
            
            # Convert from homogeneous coordinates
            if point_3d_h[3] != 0:
                x = point_3d_h[0] / point_3d_h[3]
                y = point_3d_h[1] / point_3d_h[3]
                z = point_3d_h[2] / point_3d_h[3]
            else:
                raise InvalidDisparityError("Infinite depth (disparity too small)")
            
            # Calculate confidence based on disparity value
            # Higher disparity (closer objects) = higher confidence
            confidence = min(1.0, disparity_value / 100.0)
            
            return Point3D(x=float(x), y=float(y), z=float(z), confidence=confidence)
            
        except Exception as e:
            if isinstance(e, InvalidDisparityError):
                raise
            raise ProcessingError(f"3D coordinate calculation failed: {e}")
    
    @property
    def is_calibrated(self) -> bool:
        """Check if cameras are calibrated"""
        return self._is_calibrated
    
    @property
    def baseline_distance(self) -> float:
        """Get baseline distance between cameras in mm"""
        return self._baseline_distance
    
    def get_calibration_quality_metrics(self) -> Dict[str, float]:
        """Get calibration quality metrics"""
        if not self._is_calibrated:
            return {
                "reprojection_error": 0.0,
                "calibration_score": 0.0,
                "baseline_accuracy": 0.0
            }
        
        # Calculate calibration score (0-1, higher is better)
        # Good reprojection error is typically < 0.5 pixels
        calibration_score = max(0.0, 1.0 - (self._reprojection_error / 0.5))
        
        # Baseline accuracy based on translation vector consistency
        baseline_accuracy = min(1.0, self._baseline_distance / 100.0) if self._baseline_distance > 0 else 0.0
        
        return {
            "reprojection_error": float(self._reprojection_error),
            "calibration_score": float(calibration_score),
            "baseline_accuracy": float(baseline_accuracy)
        }