"""
Dedicated Calibration Controller
"""
import threading
import time
from typing import Dict, Any, Optional, List, Tuple
from .base_controller import BaseController
from .camera_controller import CameraController
from models.plugin_system import ModuleType
from src.core.services.camera_service import CameraAccessMode

class CalibrationController(BaseController):
    """Handles calibration workflow and plugin management"""
    
    def __init__(self, model, camera_controller: CameraController, main_controller=None):
        super().__init__(main_controller)
        self.model = model
        self.camera_controller = camera_controller
        
        # Calibration state
        self.plugin_instance = None
        self.current_plugin = None
        self.left_camera_id = None
        self.right_camera_id = None
        self.is_previewing = False
        self.available_plugins = []
        
    def initialize(self) -> bool:
        """Initialize calibration controller"""
        self.refresh_plugins()
        return True
    
    def cleanup(self) -> None:
        """Cleanup calibration resources"""
        self.stop_preview()
        if self.plugin_instance and hasattr(self.plugin_instance, 'cleanup'):
            self.plugin_instance.cleanup()
    
    def refresh_plugins(self) -> List[str]:
        """Refresh available calibration plugins"""
        try:
            print("🔧 DEBUG: CalibrationController.refresh_plugins() called")
            cal_plugins = self.model.get_available_plugins(ModuleType.CALIBRATION)
            print(f"🔧 DEBUG: Got cal_plugins from model: {cal_plugins}")
            self.available_plugins = list(cal_plugins.keys()) if cal_plugins else []
            print(f"🔧 DEBUG: Calibration plugins: {self.available_plugins}")
            return self.available_plugins
        except Exception as e:
            print(f"❌ Error refreshing calibration plugins: {e}")
            import traceback
            traceback.print_exc()
            return []
    
    def load_plugin(self, plugin_name: str) -> bool:
        """Load specific calibration plugin"""
        try:
            # Unload existing plugin
            if self.plugin_instance:
                if hasattr(self.plugin_instance, 'cleanup'):
                    self.plugin_instance.cleanup()
                self.plugin_instance = None
                self.current_plugin = None
            
            # Load new plugin
            config = {
                'min_working_depth': 100,
                'max_working_depth': 2000,
                'min_quality_score': 0.3
            }
            
            instance_id = self.model.load_plugin(ModuleType.CALIBRATION, plugin_name, config)
            
            if instance_id:
                self.plugin_instance = self.model.plugin_system.get_loaded_plugin(instance_id)
                self.current_plugin = plugin_name
                
                if hasattr(self.plugin_instance, 'initialize'):
                    return self.plugin_instance.initialize(config)
                return True
            return False
            
        except Exception as e:
            print(f"❌ Error loading calibration plugin: {e}")
            return False
    
    def set_cameras(self, left_id: int, right_id: int) -> None:
        """Set camera IDs for calibration"""
        self.left_camera_id = left_id
        self.right_camera_id = right_id
    
    def start_preview(self) -> bool:
        """Start camera preview for calibration"""
        if not self.plugin_instance:
            return False
        
        if self.left_camera_id is None or self.right_camera_id is None:
            return False
        
        success = self.camera_controller.request_camera_access(
            "calibration_preview",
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
        self.camera_controller.release_camera_access("calibration_preview")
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

    def save_calibration_results(self, filepath: str) -> bool:
        """Save calibration results to file"""
        if not self.plugin_instance or not hasattr(self.plugin_instance, 'calibration_results'):
            return False
        
        try:
            results = self.plugin_instance.calibration_results
            if results:
                from pathlib import Path
                success = results.save(Path(filepath))
                if success:
                    # Also store in shared location for stereo vision access
                    self._store_shared_calibration(results)
                return success
            return False
        except Exception as e:
            print(f"❌ Error saving calibration: {e}")
            return False

    def get_calibration_summary(self) -> Optional[Dict[str, Any]]:
        """Get calibration summary for display/export"""
        if not self.plugin_instance or not hasattr(self.plugin_instance, 'calibration_results'):
            return None
        
        results = self.plugin_instance.calibration_results
        if results:
            summary = results.get_summary()
            summary['middlebury_format'] = results.get_middlebury_format()
            return summary
        return None

    def export_complete_calibration(self, filepath: str) -> bool:
        """Export complete calibration with all metadata"""
        if not self.plugin_instance or not hasattr(self.plugin_instance, 'calibration_results'):
            return False
        
        try:
            results = self.plugin_instance.calibration_results
            if results:
                return results.save(Path(filepath))
            return False
        except Exception as e:
            print(f"❌ Error exporting calibration: {e}")
            return False

    def _store_shared_calibration(self, results):
        """Store calibration in shared location for other modules"""
        # Store in main controller for access by stereo vision
        if self.main_controller:
            self.main_controller.shared_calibration_data = results

    def get_current_calibration_results(self):
        """Get current calibration results for sharing with other modules"""
        if self.plugin_instance and hasattr(self.plugin_instance, 'calibration_results'):
            return self.plugin_instance.calibration_results
        return None
    

    def capture_image_pair(self) -> bool:
        """Capture calibration image pair with preprocessing like original"""
        if not self.plugin_instance or not self.is_previewing:
            return False
        
        try:
            stereo_pair = self.camera_controller.capture_stereo_pair(
                self.left_camera_id, self.right_camera_id
            )
            
            if stereo_pair:
                # ADD THE SAME PREPROCESSING AS ORIGINAL
                target_size = (1280, 720)  # width, height
                
                # Import cv2 if not already imported
                import cv2
                
                # Resize both images to same resolution
                stereo_pair.left_image = cv2.resize(stereo_pair.left_image, target_size)
                stereo_pair.right_image = cv2.resize(stereo_pair.right_image, target_size)
                
                print(f"✅ After resize: L={stereo_pair.left_image.shape} R={stereo_pair.right_image.shape}")
                
                return self.plugin_instance.add_calibration_image(stereo_pair)
            return False
            
        except Exception as e:
            print(f"❌ Capture error: {e}")
            return False
    
    def test_pattern(self) -> Dict[str, Any]:
        """Test pattern detection"""
        if not self.plugin_instance:
            return {'error': 'No plugin loaded'}
        
        frames = self.get_camera_frames()
        if not frames:
            return {'error': 'No camera frames'}
        
        left_frame, right_frame = frames
        
        from src.core.data_structures.calibration_data import CalibrationPattern
        pattern = CalibrationPattern(
            pattern_type="chessboard",
            pattern_size=(8, 5),
            square_size=25.0
        )
        
        return self.plugin_instance.test_pattern_detection(left_frame, right_frame, pattern)
    
    def start_calibration(self, config: Dict[str, Any]) -> bool:
        """Start calibration process"""
        if not self.plugin_instance:
            return False
        
        count = self.plugin_instance.get_calibration_image_count()
        if count < 10:
            return False
        
        # Run calibration in background thread
        calibration_thread = threading.Thread(
            target=self._run_calibration,
            args=(config,),
            daemon=True
        )
        calibration_thread.start()
        return True
    
    def _run_calibration(self, config: Dict[str, Any]) -> None:
        """Run calibration in background"""
        try:
            from src.core.data_structures.calibration_data import CalibrationInput, CalibrationPattern
            
            pattern_config = config.get('pattern', {})
            pattern = CalibrationPattern(
                pattern_type=pattern_config.get('type', 'chessboard'),
                pattern_size=pattern_config.get('size', (8, 5)),
                square_size=pattern_config.get('square_size', 25.0)
            )
            
            calibration_input = CalibrationInput(
                image_pairs=self.plugin_instance.captured_images,
                pattern=pattern,
                algorithm_params=config
            )
            
            results = self.plugin_instance.calibrate(calibration_input)
            results_dict = results.get_summary()
            
            # Notify main controller
            if self.main_controller:
                self.main_controller.on_calibration_complete(results_dict)
                
        except Exception as e:
            if self.main_controller:
                self.main_controller.on_calibration_error(str(e))
    
    def get_capture_count(self) -> int:
        """Get capture count"""
        if self.plugin_instance:
            return self.plugin_instance.get_calibration_image_count()
        return 0
    
    def reset_capture(self) -> None:
        """Reset capture"""
        if self.plugin_instance:
            self.plugin_instance.clear_calibration_images()