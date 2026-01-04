# controllers/combined_detection_stereo_controller.py
"""
Complete Combined Detection + Stereo Vision Controller
Follows the project's controller architecture pattern
"""

import time
import threading
from typing import Dict, Any, List, Optional, Tuple
import numpy as np

from .base_controller import BaseController
from plugins.combined.detection_stereo_plugin import CombinedDetectionStereoPlugin, RegionalDisparityResult
from src.core.data_structures.image_data import StereoImagePair
from models.plugin_system import ModuleType
from datetime import datetime


class CombinedDetectionStereoController(BaseController):
    """Controller for combined object detection + stereo vision processing"""
    
    def __init__(self, model, camera_service, main_controller=None):
        super().__init__(main_controller)
        self.model = model  # FIXED: Use model like other controllers
        self.camera_service = camera_service
        
        # Combined plugin instance
        self.combined_plugin: Optional[CombinedDetectionStereoPlugin] = None
        
        # Plugin state
        self.current_detection_plugin = None
        self.current_stereo_plugin = None
        self.available_detection_plugins = []
        self.available_stereo_plugins = []
        
        # Camera configuration
        self.left_camera_id = None
        self.right_camera_id = None
        self.available_cameras = []
        
        # Processing state
        self.is_processing = False
        self.last_regional_results: List[RegionalDisparityResult] = []
        self.processing_stats = {}
        
        # Threading
        self.processing_thread = None
        self.stop_processing = False
        
        # Configuration
        self.config = {
            "region_padding": 25,
            "min_region_size": (80, 80),
            "max_region_size": (400, 400)
        }
    
    def initialize(self) -> bool:
        """Initialize the combined controller"""
        try:
            print("DEBUG: CombinedDetectionStereoController.initialize() called")
            
            # Refresh available plugins
            self.refresh_available_plugins()
            
            # Get initial camera list from camera service
            self.available_cameras = self.camera_service.available_cameras
            print(f"DEBUG: Initial cameras from service: {self.available_cameras}")
            
            print("Combined Detection + Stereo Controller initialized")
            return True
            
        except Exception as e:
            print(f"Failed to initialize combined controller: {e}")
            import traceback
            traceback.print_exc()
            return False
    
    def cleanup(self) -> None:
        """Cleanup controller resources"""
        try:
            # Stop any ongoing processing
            self.stop_live_processing()
            
            # Cleanup combined plugin if it exists
            if self.combined_plugin:
                # Clean up any resources if the plugin has cleanup methods
                self.combined_plugin = None
            
            print("Combined controller cleanup completed")
            
        except Exception as e:
            print(f"Error during combined controller cleanup: {e}")
    
    def activate(self) -> None:
        """Activate this controller"""
        super().activate()
        print("Combined Detection + Stereo controller activated")
        
        # Refresh data when activated
        self.refresh_available_plugins()
        self.refresh_cameras()
    
    def deactivate(self) -> None:
        """Deactivate this controller"""
        # Stop processing when deactivating
        if self.is_processing:
            self.stop_live_processing()
        
        super().deactivate()
        print("Combined Detection + Stereo controller deactivated")
    
    def refresh_available_plugins(self) -> bool:
        """Refresh available detection and stereo plugins"""
        try:
            print("DEBUG: CombinedController.refresh_available_plugins() called")
            
            # Get detection plugins through model (like other controllers)
            detection_plugins = self.model.get_available_plugins(ModuleType.OBJECT_DETECTION)
            self.available_detection_plugins = list(detection_plugins.keys()) if detection_plugins else []
            print(f"DEBUG: Detection plugins found: {self.available_detection_plugins}")
            
            # Get stereo plugins through model
            stereo_plugins = self.model.get_available_plugins(ModuleType.STEREO_VISION)
            self.available_stereo_plugins = list(stereo_plugins.keys()) if stereo_plugins else []
            print(f"DEBUG: Stereo plugins found: {self.available_stereo_plugins}")
            
            print(f"DEBUG: Refreshed plugins - Detection: {len(self.available_detection_plugins)}, "
                  f"Stereo: {len(self.available_stereo_plugins)}")
            
            return True
            
        except Exception as e:
            print(f"Error refreshing plugins: {e}")
            import traceback
            traceback.print_exc()
            return False
    
    def refresh_cameras(self) -> List[int]:
        """Refresh available cameras - called by main controller"""
        try:
            # Don't discover here, just return the current list
            # Discovery is handled by main controller
            print(f"DEBUG: CombinedController.refresh_cameras() - current cameras: {self.available_cameras}")
            return self.available_cameras
            
        except Exception as e:
            print(f"Error in refresh_cameras: {e}")
            return []
    
    def initialize_combined_plugin(self, detection_plugin_name: str, 
                                 stereo_plugin_name: str, 
                                 config: Dict[str, Any] = None) -> bool:
        """Initialize the combined plugin with detection and stereo modules"""
        try:
            print(f"DEBUG: Initializing combined plugin: {detection_plugin_name} + {stereo_plugin_name}")
            
            # Update configuration if provided
            if config:
                self.config.update(config)
            
            # Create combined plugin
            self.combined_plugin = CombinedDetectionStereoPlugin(self.config)
            
            # Load detection plugin - Use model like other controllers
            detection_plugins = self.model.get_available_plugins(ModuleType.OBJECT_DETECTION)
            if detection_plugin_name not in detection_plugins:
                raise ValueError(f"Detection plugin '{detection_plugin_name}' not found")
            
            detection_plugin_info = detection_plugins[detection_plugin_name]
            print(f"DEBUG: Detection plugin info type: {type(detection_plugin_info)}")
            
            # Check for validation errors
            if hasattr(detection_plugin_info, 'validation_errors') and detection_plugin_info.validation_errors:
                raise ValueError(f"Detection plugin has validation errors: {detection_plugin_info.validation_errors}")
            
            # Create detection-specific config (plugins may need different configs)
            detection_config = {
                "confidence_threshold": 0.7,
                "nms_threshold": 0.4,
                "device": "auto",
                **self.config  # Include combined config
            }
            
            # Instantiate the detection plugin
            detection_instance = detection_plugin_info.plugin_class(detection_config)
            print(f"DEBUG: Created detection instance: {type(detection_instance)}")
            
            if not self.combined_plugin.load_detection_plugin(detection_instance):
                raise ValueError("Failed to load detection plugin into combined plugin")
            
            # Load stereo plugin - Use model like other controllers
            stereo_plugins = self.model.get_available_plugins(ModuleType.STEREO_VISION)
            if stereo_plugin_name not in stereo_plugins:
                raise ValueError(f"Stereo plugin '{stereo_plugin_name}' not found")
            
            stereo_plugin_info = stereo_plugins[stereo_plugin_name]
            print(f"DEBUG: Stereo plugin info type: {type(stereo_plugin_info)}")
            
            # Check for validation errors
            if hasattr(stereo_plugin_info, 'validation_errors') and stereo_plugin_info.validation_errors:
                raise ValueError(f"Stereo plugin has validation errors: {stereo_plugin_info.validation_errors}")
            
            # Create stereo-specific config
            stereo_config = {
                "block_size": 15,
                "num_disparities": 64,
                "min_disparity": 0,
                **self.config  # Include combined config
            }
            
            # Instantiate the stereo plugin
            stereo_instance = stereo_plugin_info.plugin_class(stereo_config)
            print(f"DEBUG: Created stereo instance: {type(stereo_instance)}")
            
            if not self.combined_plugin.load_stereo_plugin(stereo_instance):
                raise ValueError("Failed to load stereo plugin into combined plugin")
            
            # Store current plugin names
            self.current_detection_plugin = detection_plugin_name
            self.current_stereo_plugin = stereo_plugin_name
            
            print(f"Combined plugin initialized: {detection_plugin_name} + {stereo_plugin_name}")
            return True
            
        except Exception as e:
            print(f"Failed to initialize combined plugin: {e}")
            import traceback
            traceback.print_exc()
            self.combined_plugin = None
            return False
    
    def set_stereo_cameras(self, left_camera_id: int, right_camera_id: int) -> bool:
        """Set the stereo camera pair"""
        try:
            # Get available cameras from camera service directly
            available_cameras = self.camera_service.available_cameras
            print(f"DEBUG: Available cameras from service: {available_cameras}")
            print(f"DEBUG: Trying to set cameras: left={left_camera_id}, right={right_camera_id}")
            
            # Validate cameras are available
            if left_camera_id not in available_cameras:
                print(f"Left camera {left_camera_id} not in available cameras: {available_cameras}")
                return False
            if right_camera_id not in available_cameras:
                print(f"Right camera {right_camera_id} not in available cameras: {available_cameras}")
                return False
            
            if left_camera_id == right_camera_id:
                raise ValueError("Left and right cameras must be different")
            
            self.left_camera_id = left_camera_id
            self.right_camera_id = right_camera_id
            
            print(f"Stereo cameras set: Left={left_camera_id}, Right={right_camera_id}")
            return True
            
        except Exception as e:
            print(f"Failed to set stereo cameras: {e}")
            return False
    
    def start_live_processing(self) -> bool:
        """Start live stereo processing with object detection"""
        if not self.combined_plugin:
            print("Combined plugin not initialized")
            return False
        
        if self.left_camera_id is None or self.right_camera_id is None:
            print("Stereo cameras not configured")
            return False
        
        if self.is_processing:
            print("Already processing")
            return False
        
        try:
            print(f"BEFORE ACCESS: left_id={repr(self.left_camera_id)}, right_id={repr(self.right_camera_id)}")
            # Request camera access
            left_success = self.camera_service.request_camera_access(
                'combined_stereo_left', [self.left_camera_id]
            )
            right_success = self.camera_service.request_camera_access(
                'combined_stereo_right', [self.right_camera_id]
            )
            
            if not (left_success and right_success):
                print("Failed to get camera access")
                return False
            
            print("DEBUG: About to start processing thread") 
            
            # Start processing thread
            self.stop_processing = False
            self.processing_thread = threading.Thread(target=self._processing_loop, daemon=True)
            self.processing_thread.start()
            
            self.is_processing = True
            print("Started live combined processing")
            return True
            
        except Exception as e:
            print(f"Failed to start live processing: {e}")
            return False
    
    def stop_live_processing(self):
        """Stop live processing"""
        try:
            self.stop_processing = True
            self.is_processing = False
            
            if self.processing_thread and self.processing_thread.is_alive():
                self.processing_thread.join(timeout=2.0)
            
            # Release camera access
            if self.left_camera_id is not None:
                self.camera_service.release_camera_access(self.left_camera_id, 'combined_stereo_left')
            if self.right_camera_id is not None:
                self.camera_service.release_camera_access(self.right_camera_id, 'combined_stereo_right')
            
            print("Stopped live processing")
            
        except Exception as e:
            print(f"Error stopping processing: {e}")
    
    def _processing_loop(self):
        """Main processing loop for live stereo + detection"""
        while not self.stop_processing:
            try:
                # Capture stereo frames
                stereo_frames = self._capture_stereo_frames()
                if stereo_frames is None:
                    time.sleep(0.1)
                    continue
                
                left_frame, right_frame = stereo_frames
                
                # Create stereo pair
                stereo_pair = StereoImagePair(
                    left_image=left_frame,
                    right_image=right_frame,
                    timestamp=datetime.now(),
                    image_id=f"live_{int(time.time() * 1000)}"
                )
                
                # Process with combined plugin
                regional_results = self.combined_plugin.process_stereo_pair(stereo_pair)
                
                # Update results
                self.last_regional_results = regional_results
                self.processing_stats = self.combined_plugin.get_performance_metrics()
                
                # Notify observers (for UI updates)
                if self.main_controller:
                    # Update any observers if your system supports it
                    pass
                
                time.sleep(0.033)  # ~30 FPS
                
            except Exception as e:
                print(f"Processing loop error: {e}")
                time.sleep(0.1)
    
    def _capture_stereo_frames(self) -> Optional[Tuple[np.ndarray, np.ndarray]]:
        """Capture synchronized frames from stereo cameras"""
        try:
            left_frame = self.camera_service.capture_frame(self.left_camera_id)
            right_frame = self.camera_service.capture_frame(self.right_camera_id)
            
            if left_frame is not None and right_frame is not None:
                return (left_frame, right_frame)
            
            return None
            
        except Exception as e:
            print(f"Frame capture error: {e}")
            return None
    
    def process_single_stereo_pair(self, left_image: np.ndarray, 
                                  right_image: np.ndarray) -> List[RegionalDisparityResult]:
        """Process a single stereo pair (for testing or file processing)"""
        if not self.combined_plugin:
            raise ValueError("Combined plugin not initialized")
        
        try:
            stereo_pair = StereoImagePair(
                left_image=left_image,
                right_image=right_image,
                timestamp=datetime.now(),
                image_id=f"single_{int(time.time() * 1000)}"
            )
            
            results = self.combined_plugin.process_stereo_pair(stereo_pair)
            
            # Update internal state
            self.last_regional_results = results
            self.processing_stats = self.combined_plugin.get_performance_metrics()
            
            return results
            
        except Exception as e:
            print(f"Error processing single pair: {e}")
            return []
        
    def get_rectified_left_frame(self):
        """Get the current rectified left frame for display alignment"""
        try:
            if not self.combined_plugin:
                return None
                
            # Get current stereo frames
            stereo_frames = self._capture_stereo_frames()
            if stereo_frames is None:
                return None
                
            left_frame, right_frame = stereo_frames
            
            # Get the stereo processor
            stereo_processor = getattr(self.combined_plugin, 'stereo_processor', None)
            if stereo_processor is None:
                return None
            
            # Create stereo pair and rectify
            from src.core.data_structures.image_data import StereoImagePair
            from datetime import datetime
            
            stereo_pair = StereoImagePair(
                left_image=left_frame,
                right_image=right_frame,
                timestamp=datetime.now(),
                image_id=f"rectified_{int(time.time() * 1000)}"
            )
            
            # Rectify and return left image
            rectified_pair = stereo_processor.rectify_images(stereo_pair)
            return rectified_pair.left_image
            
        except Exception as e:
            print(f"Error getting rectified left frame: {e}")
            return None

        
    def get_full_disparity_map(self):
        """Get the full disparity map and the EXACT same rectified image used for computation"""
        try:
            if not self.combined_plugin:
                print("DEBUG: No combined plugin available")
                return None
                
            # Get current stereo frames
            stereo_frames = self._capture_stereo_frames()
            if stereo_frames is None:
                print("DEBUG: No stereo frames available")
                return None
                
            left_frame, right_frame = stereo_frames
            print(f"DEBUG: Got stereo frames - left: {left_frame.shape}, right: {right_frame.shape}")
            
            # Get the stereo processor from combined plugin
            stereo_processor = getattr(self.combined_plugin, 'stereo_processor', None)
            if stereo_processor is None:
                for attr_name in ['stereo_plugin', 'stereo_vision', 'stereo_module']:
                    stereo_processor = getattr(self.combined_plugin, attr_name, None)
                    if stereo_processor is not None:
                        print(f"DEBUG: Found stereo processor as {attr_name}")
                        break
                
                if stereo_processor is None:
                    return None
            
            # Create stereo pair
            from src.core.data_structures.image_data import StereoImagePair
            from datetime import datetime
            
            stereo_pair = StereoImagePair(
                left_image=left_frame,
                right_image=right_frame,
                timestamp=datetime.now(),
                image_id=f"sync_disparity_{int(time.time() * 1000)}"
            )
            
            # Rectify ONCE and use the same rectified image for both display and disparity
            print("DEBUG: Rectifying stereo pair for synchronized processing...")
            rectified_pair = stereo_processor.rectify_images(stereo_pair)
            
            # Compute disparity on the same rectified images
            print("DEBUG: Computing disparity on synchronized rectified images...")
            full_disparity = stereo_processor.compute_disparity(rectified_pair)
            
            if full_disparity is not None:
                print(f"DEBUG: Synchronized processing complete:")
                print(f"  Rectified left: {rectified_pair.left_image.shape}")
                print(f"  Disparity map: {full_disparity.shape}")
                
                # Return both from the SAME rectification process
                return {
                    'disparity_map': full_disparity,
                    'rectified_left_image': rectified_pair.left_image,
                    'synchronized': True  # Flag to indicate this is from same process
                }
            else:
                print("DEBUG: Failed to compute disparity")
                return None
                
        except Exception as e:
            print(f"Error getting synchronized disparity: {e}")
            import traceback
            traceback.print_exc()
            return None
    
    def get_cropped_detection_images(self):
        """Get the current stereo images and detected regions"""
        if not self.last_regional_results:
            return []
        
        # Get current stereo frames
        stereo_frames = self._capture_stereo_frames()
        if not stereo_frames:
            return []
        
        left_frame, right_frame = stereo_frames
        cropped_objects = []
        
        for result in self.last_regional_results:
            bbox = result.global_bbox
            x1, y1 = int(bbox.x), int(bbox.y)
            x2, y2 = x1 + int(bbox.width), y1 + int(bbox.height)
            
            # Crop the detected region from left image
            cropped = left_frame[y1:y2, x1:x2]
            
            cropped_objects.append({
                'image': cropped,
                'detection': result.detection,
                'depth_stats': result.depth_stats,
                'bbox': bbox
            })
        
        return cropped_objects
    
    def load_calibration(self, filepath: str) -> bool:
        """Load calibration into the stereo plugin"""
        try:
            if not self.combined_plugin or not self.combined_plugin.stereo_processor:
                print("Stereo plugin not loaded")
                return False
            
            # Load calibration into the underlying stereo plugin
            success = self.combined_plugin.stereo_processor.load_calibration(filepath)
            
            if success:
                print(f"Calibration loaded into combined stereo plugin: {filepath}")
            else:
                print(f"Failed to load calibration: {filepath}")
                
            return success
            
        except Exception as e:
            print(f"Error loading calibration: {e}")
            return False
    
    def get_combined_disparity_visualization(self) -> Optional[np.ndarray]:
        """Get full-size disparity map with only detected regions"""
        if not self.last_regional_results:
            return None
        
        try:
            # Get image dimensions from the most recent processing
            # In a real implementation, you'd store this from the last processed image
            image_shape = (480, 640)  # Default, should come from actual processing
            
            return self.combined_plugin.create_combined_disparity_map(
                self.last_regional_results, image_shape
            )
            
        except Exception as e:
            print(f"Error creating combined disparity visualization: {e}")
            return None
    
    def get_detection_with_depth_info(self) -> List[Dict[str, Any]]:
        """Get detection results enhanced with depth information"""
        try:
            enhanced_detections = []
            
            for result in self.last_regional_results:
                detection_dict = {
                    'detection_id': result.detection.detection_id,
                    'class_name': result.detection.class_name,
                    'confidence': result.detection.confidence,
                    'bounding_box': {
                        'x': result.detection.bounding_box.x,
                        'y': result.detection.bounding_box.y,
                        'width': result.detection.bounding_box.width,
                        'height': result.detection.bounding_box.height
                    },
                    'depth_info': result.depth_stats,
                    'regional_disparity_shape': result.disparity_patch.shape,
                    'processing_timestamp': result.timestamp.isoformat()
                }
                enhanced_detections.append(detection_dict)
            
            return enhanced_detections
            
        except Exception as e:
            print(f"Error getting enhanced detections: {e}")
            return []
    
    def export_regional_results(self, filepath: str) -> bool:
        """Export current regional results to file"""
        try:
            import json
            
            export_data = {
                'timestamp': datetime.now().isoformat(),
                'processing_stats': self.processing_stats,
                'detection_plugin': self.current_detection_plugin,
                'stereo_plugin': self.current_stereo_plugin,
                'configuration': self.config,
                'detections_with_depth': self.get_detection_with_depth_info()
            }
            
            with open(filepath, 'w') as f:
                json.dump(export_data, f, indent=2)
            
            print(f"Exported regional results to {filepath}")
            return True
            
        except Exception as e:
            print(f"Export failed: {e}")
            return False
    
    def get_processing_stats(self) -> Dict[str, Any]:
        """Get current processing statistics"""
        return self.processing_stats.copy()
    
    def update_config(self, new_config: Dict[str, Any]):
        """Update plugin configuration"""
        try:
            self.config.update(new_config)
            
            if self.combined_plugin:
                self.combined_plugin.config.update(new_config)
            
            print("Configuration updated")
            
        except Exception as e:
            print(f"Error updating configuration: {e}")
    
    def get_available_detection_plugins(self) -> List[str]:
        """Get list of available detection plugins"""
        return self.available_detection_plugins.copy()
    
    def get_available_stereo_plugins(self) -> List[str]:
        """Get list of available stereo plugins"""
        return self.available_stereo_plugins.copy()
    
    def get_available_cameras(self) -> List[int]:
        """Get list of available cameras"""
        return self.available_cameras.copy()
    
    def is_combined_plugin_initialized(self) -> bool:
        """Check if combined plugin is initialized"""
        return self.combined_plugin is not None
    
    def get_current_plugin_info(self) -> Dict[str, str]:
        """Get information about currently loaded plugins"""
        return {
            'detection_plugin': self.current_detection_plugin or "None",
            'stereo_plugin': self.current_stereo_plugin or "None",
            'status': "Initialized" if self.combined_plugin else "Not initialized"
        }