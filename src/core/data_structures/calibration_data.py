# src/core/data_structures/calibration_data.py
"""
Calibration Data Structures
Standard data structures for calibration modules
"""

from dataclasses import dataclass
from typing import List, Dict, Any, Optional, Tuple
import numpy as np
from datetime import datetime
from pathlib import Path
import json
import yaml
from .image_data import StereoImagePair


@dataclass
class CalibrationPattern:
    """Standard calibration pattern specification"""
    pattern_type: str  # "chessboard", "circles", "asymmetric_circles"
    pattern_size: Tuple[int, int]  # (width, height) in pattern units
    square_size: float  # Real-world size in mm
    
    def validate(self) -> bool:
        """Validate pattern parameters"""
        return (self.pattern_size[0] > 0 and 
                self.pattern_size[1] > 0 and 
                self.square_size > 0)
    
    def get_total_points(self) -> int:
        """Get total number of pattern points"""
        return self.pattern_size[0] * self.pattern_size[1]


@dataclass 
class CalibrationResults:
    """Standardized calibration output - used by all stereo modules"""
    
    # Individual camera parameters (REQUIRED fields first)
    camera_matrix_left: np.ndarray      # (3x3) intrinsic matrix
    camera_matrix_right: np.ndarray     # (3x3) intrinsic matrix
    distortion_left: np.ndarray         # (5,) or (8,) distortion coefficients
    distortion_right: np.ndarray        # (5,) or (8,) distortion coefficients
    
    # Stereo pair parameters (REQUIRED)
    rotation_matrix: np.ndarray         # (3x3) rotation between cameras
    translation_vector: np.ndarray      # (3,) translation between cameras
    essential_matrix: np.ndarray        # (3x3) essential matrix
    fundamental_matrix: np.ndarray      # (3x3) fundamental matrix
    
    # Quality metrics (REQUIRED)
    reprojection_error: float           # RMS reprojection error in pixels
    baseline_distance: float            # Distance between cameras in mm
    
    # Metadata (REQUIRED)
    calibration_timestamp: datetime
    image_size: Tuple[int, int]         # (width, height)
    num_images_used: int
    calibration_method: str
    pattern_used: CalibrationPattern
    
    # Optional fields with defaults (OPTIONAL fields last)
    rectification_map_left: Optional[Tuple[np.ndarray, np.ndarray]] = None
    rectification_map_right: Optional[Tuple[np.ndarray, np.ndarray]] = None
    R1: Optional[np.ndarray] = None     # Left rectification rotation
    R2: Optional[np.ndarray] = None     # Right rectification rotation  
    P1: Optional[np.ndarray] = None     # Left projection matrix
    P2: Optional[np.ndarray] = None     # Right projection matrix
    Q: Optional[np.ndarray] = None      # Disparity-to-depth mapping matrix
    
    # Enhanced parameters for Middlebury compatibility
    disparity_offset: int = 0
    num_disparities: int = 96
    disparity_min: int = 0
    disparity_max: int = 96
    
    # Enhanced depth analysis
    depth_range_min: float = 0.0
    depth_range_max: float = 1000.0
    depth_resolution: float = 1.0
    depth_accuracy: Dict[str, Any] = None
    
    # Camera-specific parameters
    focal_length_x: float = 0.0
    focal_length_y: float = 0.0
    principal_point_x: float = 0.0
    principal_point_y: float = 0.0
    
    # Quality metrics
    rectification_quality: Dict[str, float] = None
    epipolar_error: float = 0.0
    
    def __post_init__(self):
        if self.depth_accuracy is None:
            self.depth_accuracy = {}
        if self.rectification_quality is None:
            self.rectification_quality = {}
    
    def save(self, filepath: Path) -> bool:
        """Save calibration results to clean, readable file"""
        try:
            data = {
                # Camera matrices (convert numpy to lists)
                'camera_matrix_left': self.camera_matrix_left.tolist(),
                'camera_matrix_right': self.camera_matrix_right.tolist(),
                'distortion_left': self.distortion_left.tolist(),
                'distortion_right': self.distortion_right.tolist(),
                
                # Stereo parameters
                'rotation_matrix': self.rotation_matrix.tolist(),
                'translation_vector': self.translation_vector.tolist(),
                'essential_matrix': self.essential_matrix.tolist(),
                'fundamental_matrix': self.fundamental_matrix.tolist(),
                
                # Simple scalars
                'reprojection_error': float(self.reprojection_error),
                'baseline_distance': float(self.baseline_distance),
                'image_size': list(self.image_size),
                'num_images_used': int(self.num_images_used),
                'calibration_method': self.calibration_method,
                
                # Pattern info
                'pattern_used': {
                    'pattern_type': self.pattern_used.pattern_type,
                    'pattern_size': list(self.pattern_used.pattern_size),
                    'square_size': float(self.pattern_used.square_size)
                },
                
                # Timestamp as string
                'calibration_timestamp': self.calibration_timestamp.isoformat(),
            }
            
            # Add rectification data if available (convert to lists)
            if self.R1 is not None:
                data.update({
                    'R1': self.R1.tolist(),
                    'R2': self.R2.tolist(),
                    'P1': self.P1.tolist(),
                    'P2': self.P2.tolist(),
                    'Q': self.Q.tolist()
                })
            
            # Add enhanced parameters as simple values
            data.update({
                'disparity_offset': int(self.disparity_offset),
                'num_disparities': int(self.num_disparities),
                'disparity_min': int(self.disparity_min),
                'disparity_max': int(self.disparity_max),
                'depth_range_min': float(self.depth_range_min),
                'depth_range_max': float(self.depth_range_max),
                'depth_resolution': float(self.depth_resolution),
                'focal_length_x': float(self.focal_length_x),
                'focal_length_y': float(self.focal_length_y),
                'principal_point_x': float(self.principal_point_x),
                'principal_point_y': float(self.principal_point_y),
                'epipolar_error': float(self.epipolar_error)
            })
            
            # Save clean YAML
            with open(filepath, 'w') as f:
                yaml.dump(data, f, default_flow_style=False, sort_keys=False)
            
            print(f"✅ Saved clean calibration to {filepath}")
            return True
            
        except Exception as e:
            print(f"❌ Error saving calibration: {e}")
            return False
    
    @classmethod
    def load(cls, filepath: Path) -> 'CalibrationResults':
        """Load calibration results from file"""
        try:
            with open(filepath, 'r') as f:
                data = yaml.safe_load(f)
            
            # Reconstruct pattern
            pattern_data = data['pattern_used']
            pattern = CalibrationPattern(
                pattern_type=pattern_data['pattern_type'],
                pattern_size=tuple(pattern_data['pattern_size']),
                square_size=pattern_data['square_size']
            )
            
            # Create CalibrationResults
            results = cls(
                camera_matrix_left=np.array(data['camera_matrix_left']),
                camera_matrix_right=np.array(data['camera_matrix_right']),
                distortion_left=np.array(data['distortion_left']),
                distortion_right=np.array(data['distortion_right']),
                rotation_matrix=np.array(data['rotation_matrix']),
                translation_vector=np.array(data['translation_vector']),
                essential_matrix=np.array(data['essential_matrix']),
                fundamental_matrix=np.array(data['fundamental_matrix']),
                reprojection_error=data['reprojection_error'],
                baseline_distance=data['baseline_distance'],
                calibration_timestamp=datetime.fromisoformat(data['calibration_timestamp']),
                image_size=tuple(data['image_size']),
                num_images_used=data['num_images_used'],
                calibration_method=data['calibration_method'],
                pattern_used=pattern,
                # Enhanced parameters
                disparity_offset=data.get('disparity_offset', 0),
                num_disparities=data.get('num_disparities', 96),
                disparity_min=data.get('disparity_min', 0),
                disparity_max=data.get('disparity_max', 96),
                depth_range_min=data.get('depth_range_min', 0.0),
                depth_range_max=data.get('depth_range_max', 1000.0),
                depth_resolution=data.get('depth_resolution', 1.0),
                depth_accuracy=data.get('depth_accuracy', {}),
                focal_length_x=data.get('focal_length_x', 0.0),
                focal_length_y=data.get('focal_length_y', 0.0),
                principal_point_x=data.get('principal_point_x', 0.0),
                principal_point_y=data.get('principal_point_y', 0.0),
                rectification_quality=data.get('rectification_quality', {}),
                epipolar_error=data.get('epipolar_error', 0.0)
            )
            
            # Add rectification data if available
            if 'R1' in data:
                results.R1 = np.array(data['R1'])
                results.R2 = np.array(data['R2'])
                results.P1 = np.array(data['P1'])
                results.P2 = np.array(data['P2'])
                results.Q = np.array(data['Q'])
            
            return results
            
        except Exception as e:
            raise ValueError(f"Error loading calibration: {e}")
    
    def get_quality_score(self) -> float:
        """Get overall calibration quality score (0-1)"""
        # Normalize reprojection error (lower is better)
        error_score = max(0, 1.0 - (self.reprojection_error / 1.0))
        
        # Normalize baseline distance (reasonable range: 50-200mm)
        baseline_score = 1.0 if 50 <= self.baseline_distance <= 200 else 0.5
        
        # Consider number of images used (more is better, up to a point)
        image_score = min(1.0, self.num_images_used / 20.0)
        
        # Weighted combination
        overall_score = (0.5 * error_score + 0.3 * baseline_score + 0.2 * image_score)
        
        return max(0.0, min(1.0, overall_score))
    
    def get_summary(self) -> Dict[str, Any]:
        """Get human-readable calibration summary"""
        return {
            'quality_score': self.get_quality_score(),
            'reprojection_error_pixels': round(self.reprojection_error, 3),
            'baseline_distance_mm': round(self.baseline_distance, 1),
            'images_used': self.num_images_used,
            'calibration_date': self.calibration_timestamp.strftime('%Y-%m-%d %H:%M:%S'),
            'method': self.calibration_method,
            'pattern': f"{self.pattern_used.pattern_type} {self.pattern_used.pattern_size}",
            'middlebury_compatible': True,
            'enhanced_features': {
                'disparity_params': f"ndisp={self.num_disparities}, vmin={self.disparity_min}, vmax={self.disparity_max}",
                'depth_range': f"{self.depth_range_min:.0f}-{self.depth_range_max:.0f}mm",
                'focal_length': f"fx={self.focal_length_x:.1f}, fy={self.focal_length_y:.1f}",
                'epipolar_error': f"{self.epipolar_error:.3f}px"
            }
        }
    
    def get_middlebury_format(self) -> str:
        """Return parameters in Middlebury dataset format"""
        return f"""cam0=[{self.focal_length_x:.2f} 0 {self.principal_point_x:.2f}; 0 {self.focal_length_y:.2f} {self.principal_point_y:.2f}; 0 0 1]
cam1=[{self.focal_length_x:.2f} 0 {self.principal_point_x:.2f}; 0 {self.focal_length_y:.2f} {self.principal_point_y:.2f}; 0 0 1]
doffs={self.disparity_offset}
baseline={self.baseline_distance:.2f}
width={self.image_size[0]}
height={self.image_size[1]}
ndisp={self.num_disparities}
vmin={self.disparity_min}
vmax={self.disparity_max}"""


@dataclass
class CalibrationInput:
    """Standard input for calibration process"""
    image_pairs: List[StereoImagePair]
    pattern: CalibrationPattern
    algorithm_params: Dict[str, Any]
    validation_split: float = 0.2  # Fraction for validation
    
    def validate(self) -> bool:
        """Validate calibration input"""
        if len(self.image_pairs) < 10:
            return False
        if not self.pattern.validate():
            return False
        if not (0.0 <= self.validation_split <= 0.5):
            return False
        return True
    
    def split_for_validation(self) -> Tuple[List[StereoImagePair], List[StereoImagePair]]:
        """Split images into calibration and validation sets"""
        total_images = len(self.image_pairs)
        validation_count = int(total_images * self.validation_split)
        
        # Use last images for validation to ensure good distribution
        calibration_images = self.image_pairs[:-validation_count] if validation_count > 0 else self.image_pairs
        validation_images = self.image_pairs[-validation_count:] if validation_count > 0 else []
        
        return calibration_images, validation_images