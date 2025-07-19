"""
Dedicated Stereo Vision Controller
"""
import threading
import time
import numpy as np
from typing import Dict, Any, Optional, List, Tuple
from .base_controller import BaseController
from .camera_controller import CameraController
from models.plugin_system import ModuleType
from src.core.services.camera_service import CameraAccessMode

class StereoVisionController(BaseController):
    """Handles stereo vision workflow and plugin management"""
    
    def __init__(self, model, camera_controller: CameraController, main_controller=None):
        super().__init__(main_controller)
        self.model = model
        self.camera_controller = camera_controller
        
        # Stereo vision state
        self.plugin_instance = None
        self.current_plugin = None
        self.left_camera_id = None
        self.right_camera_id = None
        self.is_previewing = False
        self.available_plugins = []
        
        # Calibration state
        self.calibration_loaded = False
        self.calibration_data = None
        
        # Processing state
        self.last_disparity_map = None
        self.processing_stats = {
            'processing_time_ms': 0,
            'valid_pixels_percent': 0,
            'depth_range': (0, 0),
            'fps': 0
        }
        
    def initialize(self) -> bool:
        """Initialize stereo vision controller"""
        self.refresh_plugins()
        return True
    
    def cleanup(self) -> None:
        """Cleanup stereo vision resources"""
        self.stop_preview()
        if self.plugin_instance and hasattr(self.plugin_instance, 'cleanup'):
            self.plugin_instance.cleanup()
    
    def refresh_plugins(self) -> List[str]:
        """Refresh available stereo vision plugins"""
        try:
            print("🔧 DEBUG: StereoVisionController.refresh_plugins() called")
            stereo_plugins = self.model.get_available_plugins(ModuleType.STEREO_VISION)
            print(f"🔧 DEBUG: Got stereo_plugins from model: {stereo_plugins}")
            self.available_plugins = list(stereo_plugins.keys()) if stereo_plugins else []
            print(f"🔧 DEBUG: Stereo vision plugins: {self.available_plugins}")
            return self.available_plugins
        except Exception as e:
            print(f"❌ Error refreshing stereo vision plugins: {e}")
            import traceback
            traceback.print_exc()
            return []
    
    def load_plugin(self, plugin_name: str) -> bool:
        """Load specific stereo vision plugin"""
        try:
            # Unload existing plugin
            if self.plugin_instance:
                if hasattr(self.plugin_instance, 'cleanup'):
                    self.plugin_instance.cleanup()
                self.plugin_instance = None
                self.current_plugin = None
            
            # Load new plugin
            config = {
                'algorithm': 'SGBM' if 'sgbm' in plugin_name.lower() else 'BM',
                'block_size': 15,
                'num_disparities': 96,
                'min_disparity': 0
            }
            
            instance_id = self.model.load_plugin(ModuleType.STEREO_VISION, plugin_name, config)
            
            if instance_id:
                self.plugin_instance = self.model.plugin_system.get_loaded_plugin(instance_id)
                self.current_plugin = plugin_name
                
                if hasattr(self.plugin_instance, 'initialize'):
                    return self.plugin_instance.initialize(config)
                return True
            return False
            
        except Exception as e:
            print(f"❌ Error loading stereo vision plugin: {e}")
            return False
    
    def load_calibration_from_file(self, calibration_file: str) -> bool:
        """Load calibration from file"""
        if not self.plugin_instance:
            return False
        
        try:
            success = self.plugin_instance.load_calibration(calibration_file)
            if success:
                self.calibration_loaded = True
                # Get calibration info
                if hasattr(self.plugin_instance, 'get_calibration_quality_metrics'):
                    self.calibration_data = self.plugin_instance.get_calibration_quality_metrics()
                    self.calibration_data['baseline_distance'] = self.plugin_instance.baseline_distance
                return True
            return False
        except Exception as e:
            print(f"❌ Error loading calibration: {e}")
            return False
    
    def use_calibration_from_module(self) -> bool:
        """Use calibration from calibration module"""
        # This would interface with the calibration controller
        # For now, return False as placeholder
        return False
    
    def set_cameras(self, left_id: int, right_id: int) -> None:
        """Set camera IDs for stereo vision"""
        self.left_camera_id = left_id
        self.right_camera_id = right_id
    
    def start_preview(self) -> bool:
        """Start camera preview for stereo vision"""
        if not self.plugin_instance or not self.calibration_loaded:
            return False
        
        if self.left_camera_id is None or self.right_camera_id is None:
            return False
        
        success = self.camera_controller.request_camera_access(
            "stereo_vision_preview",
            [self.left_camera_id, self.right_camera_id],
            CameraAccessMode.SHARED
        )
        
        if success:
            streaming_success = self.camera_controller.start_streaming()
            if streaming_success:
                self.is_previewing = True
                return True
        
        return False
    
    def stop_preview(self) -> None:
        """Stop camera preview"""
        self.camera_controller.release_camera_access("stereo_vision_preview")
        self.is_previewing = False
    
    def get_camera_frames(self) -> Optional[Tuple]:
        """Get current camera frames"""
        if not self.is_previewing or self.left_camera_id is None or self.right_camera_id is None:
            return None
        
        left_frame = self.camera_controller.get_latest_frame(self.left_camera_id)
        right_frame = self.camera_controller.get_latest_frame(self.right_camera_id)
        
        if left_frame is not None and right_frame is not None:
            return (left_frame, right_frame)
        
        # Fallback to direct capture
        left_frame = self.camera_controller.capture_frame(self.left_camera_id)
        right_frame = self.camera_controller.capture_frame(self.right_camera_id)
        
        if left_frame is not None and right_frame is not None:
            return (left_frame, right_frame)
        
        return None
    
    def compute_disparity(self, stereo_frames: Tuple[np.ndarray, np.ndarray]) -> Optional[np.ndarray]:
        """Compute disparity map from stereo frames"""
        if not self.plugin_instance or not self.calibration_loaded:
            return None
        
        try:
            start_time = time.time()
            
            left_frame, right_frame = stereo_frames
            
            # Create stereo image pair
            from src.core.data_structures.image_data import StereoImagePair
            from datetime import datetime
            
            stereo_pair = StereoImagePair(
                left_image=left_frame,
                right_image=right_frame,
                timestamp=datetime.now(),
                image_id=f"stereo_{int(time.time() * 1000)}"
            )
            
            # Rectify images
            rectified_pair = self.plugin_instance.rectify_images(stereo_pair)
            
            # Compute disparity
            disparity_map = self.plugin_instance.compute_disparity(rectified_pair)
            
            # Update processing stats
            processing_time = (time.time() - start_time) * 1000
            valid_pixels = np.sum(disparity_map > 0)
            total_pixels = disparity_map.size
            valid_percent = (valid_pixels / total_pixels) * 100
            
            min_depth = np.min(disparity_map[disparity_map > 0]) if valid_pixels > 0 else 0
            max_depth = np.max(disparity_map) if valid_pixels > 0 else 0
            
            self.processing_stats = {
                'processing_time_ms': processing_time,
                'valid_pixels_percent': valid_percent,
                'depth_range': (min_depth, max_depth),
                'fps': 1000 / processing_time if processing_time > 0 else 0
            }
            
            self.last_disparity_map = disparity_map
            return disparity_map
            
        except Exception as e:
            print(f"❌ Error computing disparity: {e}")
            return None
    
    def update_algorithm_parameters(self, params: Dict[str, Any]) -> None:
        """Update algorithm parameters"""
        if not self.plugin_instance:
            return
        
        try:
            # Update the plugin's configuration
            if hasattr(self.plugin_instance, 'config'):
                self.plugin_instance.config.update(params)
            
            # Reinitialize the matcher with new parameters
            if hasattr(self.plugin_instance, '_init_sgbm_matcher'):
                self.plugin_instance._init_sgbm_matcher()
            elif hasattr(self.plugin_instance, '_init_bm_matcher'):
                self.plugin_instance._init_bm_matcher()
                
        except Exception as e:
            print(f"❌ Error updating parameters: {e}")
    
    def export_disparity_map(self, filepath: str) -> bool:
        """Export current disparity map"""
        if self.last_disparity_map is None:
            return False
        
        try:
            import cv2
            # Convert to 8-bit for saving
            disparity_8bit = cv2.convertScaleAbs(self.last_disparity_map, alpha=255/96)
            cv2.imwrite(filepath, disparity_8bit)
            return True
        except Exception as e:
            print(f"❌ Error exporting disparity map: {e}")
            return False
    
    def export_point_cloud(self, filepath: str) -> bool:
        """Export point cloud from current disparity map"""
        if not self.plugin_instance or self.last_disparity_map is None:
            return False
        
        try:
            # Get current frames for color information
            frames = self.get_camera_frames()
            if not frames:
                return False
            
            left_frame, right_frame = frames
            
            # Create rectified pair (simplified)
            from src.core.data_structures.image_data import CalibratedImagePair
            from datetime import datetime
            
            rectified_pair = CalibratedImagePair(
                left_image=left_frame,
                right_image=right_frame,
                timestamp=datetime.now(),
                image_id="export"
            )
            
            # Generate point cloud
            point_cloud = self.plugin_instance.generate_point_cloud(
                self.last_disparity_map, rectified_pair, left_frame
            )
            
            # Save as PLY file
            if filepath.endswith('.ply'):
                self._save_ply(point_cloud, filepath)
            else:
                np.save(filepath, point_cloud)
            
            return True
            
        except Exception as e:
            print(f"❌ Error exporting point cloud: {e}")
            return False
    
    def _save_ply(self, point_cloud: np.ndarray, filepath: str) -> None:
        """Save point cloud as PLY file"""
        with open(filepath, 'w') as f:
            f.write("ply\n")
            f.write("format ascii 1.0\n")
            f.write(f"element vertex {len(point_cloud)}\n")
            f.write("property float x\n")
            f.write("property float y\n")
            f.write("property float z\n")
            if point_cloud.shape[1] > 3:
                f.write("property uchar red\n")
                f.write("property uchar green\n")
                f.write("property uchar blue\n")
            f.write("end_header\n")
            
            for point in point_cloud:
                if point_cloud.shape[1] > 3:
                    f.write(f"{point[0]:.3f} {point[1]:.3f} {point[2]:.3f} {int(point[3])} {int(point[4])} {int(point[5])}\n")
                else:
                    f.write(f"{point[0]:.3f} {point[1]:.3f} {point[2]:.3f}\n")
    
    def load_calibration_from_results(self, calibration_results) -> bool:
        """Load calibration from CalibrationResults object"""
        if not self.plugin_instance:
            return False
        
        try:
            # Store calibration data
            self.calibration_data = {
                'camera_matrix_left': calibration_results.camera_matrix_left,
                'camera_matrix_right': calibration_results.camera_matrix_right,
                'distortion_left': calibration_results.distortion_left,
                'distortion_right': calibration_results.distortion_right,
                'rotation_matrix': calibration_results.rotation_matrix,
                'translation_vector': calibration_results.translation_vector,
                'essential_matrix': calibration_results.essential_matrix,
                'fundamental_matrix': calibration_results.fundamental_matrix,
                'baseline_distance': calibration_results.baseline_distance,
                'image_size': calibration_results.image_size,
            }
            
            # If plugin supports direct calibration loading
            if hasattr(self.plugin_instance, 'load_calibration_from_data'):
                success = self.plugin_instance.load_calibration_from_data(self.calibration_data)
            else:
                # Fallback: save to temp file and load
                import tempfile
                with tempfile.NamedTemporaryFile(mode='w', suffix='.yaml', delete=False) as f:
                    calibration_results.save(Path(f.name))
                    success = self.plugin_instance.load_calibration(f.name)
            
            if success:
                self.calibration_loaded = True
                self._baseline_distance = calibration_results.baseline_distance
                print(f"✅ Loaded calibration from module - baseline: {self._baseline_distance:.1f}mm")
                return True
            
            return False
            
        except Exception as e:
            print(f"❌ Error loading calibration from results: {e}")
            return False

    def use_calibration_from_module(self) -> bool:
        """Use calibration from calibration module (called by main controller)"""
        # This gets called when main controller has calibration data
        return True  # Main controller handles the actual loading
    
    def get_processing_stats(self) -> Dict[str, Any]:
        """Get current processing statistics"""
        return self.processing_stats.copy()
    
    def get_calibration_info(self) -> Dict[str, Any]:
        """Get calibration information"""
        if not self.calibration_loaded or not self.calibration_data:
            return {'loaded': False}
        
        return {
            'loaded': True,
            'baseline_distance': self.calibration_data.get('baseline_distance', 0),
            'reprojection_error': self.calibration_data.get('reprojection_error', 0),
            'calibration_score': self.calibration_data.get('calibration_score', 0)
        }