"""
Simplified Main Controller - Orchestrates other controllers
"""
import tkinter as tk
from typing import Dict, Any
from controllers.combined_detection_stereo_controller import CombinedDetectionStereoController
from controllers.stereo_vision_controller import StereoVisionController
from models.application_model import ApplicationModel
from src.core.services.camera_service import CameraService
from views.main_view import MainView
from models.plugin_system import ModuleType

from .camera_controller import CameraController
from .calibration_controller import CalibrationController
from .object_detection_controller import ObjectDetectionController
from .plugin_controller import PluginController


class MainController:
    """Simplified main controller that orchestrates specialized controllers"""
    
    def __init__(self, root: tk.Tk):
        self.root = root
        self.model = ApplicationModel()
        self.view = MainView(root)
        self.shared_calibration_data = None
        
        # Initialize specialized controllers
        self.camera_service = CameraService()
        self.camera_controller = CameraController(self.camera_service, self)
        self.calibration_controller = CalibrationController(self.model, self.camera_controller, self)
        self.detection_controller = ObjectDetectionController(self.model, self)
        self.stereo_vision_controller = StereoVisionController(self.model, self.camera_controller, self)
        self.plugin_controller = PluginController(self.model, self)
        self.combined_controller = CombinedDetectionStereoController(
            self.model, self.camera_service, self
        )
        
        # Current active controller
        self.active_controller = None
        
        self._setup_application()
    
    def _setup_application(self):
        """Setup the application"""
        
        # Initialize all controllers
        self.camera_controller.initialize()
        self.plugin_controller.initialize()
        self.detection_controller.initialize()
        self.calibration_controller.initialize()
        self.stereo_vision_controller.initialize()
        self.combined_controller.initialize()
        
        # Setup view
        self._register_view_callbacks()
        self.view.setup_ui()
        self._register_subview_callbacks()
        
        # Initialize content
        self._initialize_content()
        
        self._update_calibration_plugins()
        self._update_detection_plugins()
    
    def _register_view_callbacks(self):
        """Register main view callbacks"""
        callbacks = {
            'file_new': self._handle_file_new,
            'file_open': self._handle_file_open,
            'file_save': self._handle_file_save,
            'show_calibration': self._handle_show_calibration,
            'show_object_detection': self._handle_show_object_detection,
            'show_plugin_manager': self._handle_show_plugin_manager,
            'show_camera_manager': self._handle_show_camera_manager,
            'refresh_plugins': self._handle_refresh_plugins,
            'show_about': self._handle_show_about,
            'window_closing': self._handle_window_closing,
            'show_stereo_vision': self._handle_show_stereo_vision,
            'show_combined_detection_stereo': self._handle_show_combined_detection_stereo,
        }
        
        for event, callback in callbacks.items():
            self.view.register_callback(event, callback)
    
    def _register_subview_callbacks(self):
        """Register callbacks for specialized controllers"""
        # Calibration callbacks
        calibration_callbacks = {
            'detect_cameras': lambda: self.camera_controller.discover_cameras(),
            'refresh_plugins': self._handle_calibration_refresh_plugins,
            'load_plugin': self._handle_calibration_load_plugin,
            'start_preview': lambda l, r: self._handle_calibration_preview(l, r),
            'stop_preview': lambda: self.calibration_controller.stop_preview(),
            'get_camera_frames': lambda: self.calibration_controller.get_camera_frames(),
            'capture_image_pair': lambda: self.calibration_controller.capture_image_pair(),
            'test_pattern': lambda: self.calibration_controller.test_pattern(),
            'start_calibration': lambda config: self.calibration_controller.start_calibration(config),
            'reset_capture': lambda: self.calibration_controller.reset_capture(),
            'get_capture_count': lambda: self.calibration_controller.get_capture_count(),
            'save_calibration': lambda filepath: self.calibration_controller.save_calibration_results(filepath),
            'get_calibration_summary': lambda: self.calibration_controller.get_calibration_summary(),
            'export_complete_calibration': lambda filepath: self.calibration_controller.export_complete_calibration(filepath),
        }
        
        # Detection callbacks
        detection_callbacks = {
            'refresh_plugins': lambda: self._update_detection_plugins(),
            'plugin_selected': lambda plugin: self.detection_controller.load_plugin(plugin),
            'detect_frame': lambda frame: self.detection_controller.detect_objects(frame),
            'update_detection_settings': lambda settings: self.detection_controller.update_settings(settings),
        }
        
        stereo_callbacks = {
            'refresh_plugins': lambda: self._update_stereo_plugins(),
            'load_plugin': lambda plugin: self.stereo_vision_controller.load_plugin(plugin),
            'detect_cameras': lambda: self.camera_controller.discover_cameras(),
            'load_calibration_file': lambda filepath: self.stereo_vision_controller.load_calibration_from_file(filepath),
            'use_calibration_module': lambda: self._use_calibration_from_module(),  # NEW: Implement this
            'start_stereo_preview': lambda l, r: self._handle_stereo_preview(l, r),
            'stop_stereo_preview': lambda: self.stereo_vision_controller.stop_preview(),
            'get_camera_frames': lambda: self.stereo_vision_controller.get_camera_frames(),
            'compute_disparity': lambda frames: self.stereo_vision_controller.compute_disparity(frames),
            'update_algorithm_parameters': lambda params: self.stereo_vision_controller.update_algorithm_parameters(params),
            'get_processing_stats': lambda: self.stereo_vision_controller.get_processing_stats(),
            'export_disparity_map': lambda filepath: self.stereo_vision_controller.export_disparity_map(filepath),
            'export_point_cloud': lambda filepath: self.stereo_vision_controller.export_point_cloud(filepath),
        }
        
        # Plugin callbacks
        plugin_callbacks = {
            'refresh_plugins': lambda: self.plugin_controller.discover_plugins(),
        }
        
        combined_callbacks = {
            # Plugin refresh callbacks - these need to update the COMBINED view specifically
            'refresh_detection_plugins': lambda: self._update_combined_detection_plugins(),
            'refresh_stereo_plugins': lambda: self._update_combined_stereo_plugins(),
            
            # Plugin initialization
            'initialize_combined_plugin': lambda det_plugin, stereo_plugin, config: 
                self.combined_controller.initialize_combined_plugin(det_plugin, stereo_plugin, config),
            
            # Camera management
            'set_stereo_cameras': lambda left_id, right_id: 
                self.combined_controller.set_stereo_cameras(left_id, right_id),
            'detect_cameras': lambda: self._update_combined_cameras(),
            'get_available_cameras': lambda: self.camera_service.available_cameras,
            
            # Processing controls
            'start_live_processing': lambda: self.combined_controller.start_live_processing(),
            'stop_live_processing': lambda: self.combined_controller.stop_live_processing(),
            'process_single_pair': lambda left_img, right_img: 
                self.combined_controller.process_single_stereo_pair(left_img, right_img),
            
            # Results and stats
            'get_enhanced_detections': lambda: self.combined_controller.get_detection_with_depth_info(),
            'get_processing_stats': lambda: self.combined_controller.get_processing_stats(),
            'export_results': lambda filepath: self.combined_controller.export_regional_results(filepath),
            'get_combined_disparity': lambda: self.combined_controller.get_combined_disparity_visualization(),
            'update_config': lambda config: self.combined_controller.update_config(config),
            'load_calibration': lambda filepath: self.combined_controller.load_calibration(filepath),
            'get_3d_coordinates': lambda result: self.combined_controller.get_3d_coordinates(result),
            'get_cropped_images': lambda: self.combined_controller.get_cropped_detection_images(),
            
            'get_current_stereo_frames': lambda: self.combined_controller._capture_stereo_frames(),
            'get_left_camera_frame': lambda: self.camera_service.capture_frame(self.combined_controller.left_camera_id) if self.combined_controller.left_camera_id is not None else None,
            'capture_single_frame': lambda camera_id: self.camera_service.capture_frame(camera_id),
            'get_full_disparity_map': lambda: self.combined_controller.get_full_disparity_map(),
            'get_rectified_left_frame': lambda: self.combined_controller.get_rectified_left_frame(),
        }
        
        
        
        # Register with views
        self.view.register_calibration_callbacks(calibration_callbacks)
        self.view.register_detection_callbacks(detection_callbacks)
        self.view.register_stereo_callbacks(stereo_callbacks)
        self.view.register_plugin_callbacks(plugin_callbacks)
        self.view.register_combined_callbacks(combined_callbacks)
    
    def _use_calibration_from_module(self) -> bool:
        """Use calibration data from calibration module in stereo vision"""
        if self.shared_calibration_data:
            # Pass calibration data directly to stereo vision controller
            success = self.stereo_vision_controller.load_calibration_from_results(self.shared_calibration_data)
            return success
        else:
            # Try to get current calibration from calibration controller
            current_calibration = self.calibration_controller.get_current_calibration_results()
            if current_calibration:
                self.shared_calibration_data = current_calibration
                success = self.stereo_vision_controller.load_calibration_from_results(current_calibration)
                return success
        
        return False

    

    def _update_combined_detection_plugins(self):
        """Update detection plugins specifically for combined view"""
        try:
            print("DEBUG: _update_combined_detection_plugins() called")
            
            # Get detection plugins from model
            detection_plugins = self.model.get_available_plugins(ModuleType.OBJECT_DETECTION)
            detection_plugin_names = list(detection_plugins.keys()) if detection_plugins else []
            
            print(f"DEBUG: Found {len(detection_plugin_names)} detection plugins: {detection_plugin_names}")
            
            # Update combined view specifically
            if hasattr(self.view, 'combined_view') and self.view.combined_view:
                # Get current stereo plugins to maintain both lists
                stereo_plugins = self.model.get_available_plugins(ModuleType.STEREO_VISION)
                stereo_plugin_names = list(stereo_plugins.keys()) if stereo_plugins else []
                
                # Update both plugin lists in combined view
                self.view.combined_view.update_available_plugins(
                    detection_plugins=detection_plugin_names,
                    stereo_plugins=stereo_plugin_names
                )
                print(" Updated combined view detection plugins")
            else:
                print(" Combined view not available")
                
        except Exception as e:
            print(f" Error updating combined detection plugins: {e}")
            import traceback
            traceback.print_exc()

    def _update_combined_stereo_plugins(self):
        """Update stereo plugins specifically for combined view"""
        try:
            print("DEBUG: _update_combined_stereo_plugins() called")
            
            # Get stereo plugins from model
            stereo_plugins = self.model.get_available_plugins(ModuleType.STEREO_VISION)
            stereo_plugin_names = list(stereo_plugins.keys()) if stereo_plugins else []
            
            print(f"DEBUG: Found {len(stereo_plugin_names)} stereo plugins: {stereo_plugin_names}")
            
            # Update combined view specifically
            if hasattr(self.view, 'combined_view') and self.view.combined_view:
                # Get current detection plugins to maintain both lists
                detection_plugins = self.model.get_available_plugins(ModuleType.OBJECT_DETECTION)
                detection_plugin_names = list(detection_plugins.keys()) if detection_plugins else []
                
                # Update both plugin lists in combined view
                self.view.combined_view.update_available_plugins(
                    detection_plugins=detection_plugin_names,
                    stereo_plugins=stereo_plugin_names
                )
                print(" Updated combined view stereo plugins")
            else:
                print(" Combined view not available")
                
        except Exception as e:
            print(f" Error updating combined stereo plugins: {e}")
            import traceback
            traceback.print_exc()

    def _update_combined_cameras(self):
        """Update cameras specifically for combined view"""
        try:
            print("DEBUG: _update_combined_cameras() called")
            
            # Discover cameras
            cameras = self.camera_controller.discover_cameras()
            print(f"DEBUG: Found cameras: {cameras}")
            
            # Update combined view camera lists
            if hasattr(self.view, 'combined_view') and self.view.combined_view:
                self.view.combined_view._update_camera_lists(cameras)
                print(" Updated combined view camera lists")
            else:
                print(" Combined view not available")
                
        except Exception as e:
            print(f" Error updating combined cameras: {e}")
            import traceback
            traceback.print_exc()

    def _update_combined_plugins(self):
        """Update available plugins for combined processing"""
        try:
            print("DEBUG: _update_combined_plugins() called")
            
            # Get both types of plugins
            detection_plugins = self.model.get_available_plugins(ModuleType.OBJECT_DETECTION)
            detection_plugin_names = list(detection_plugins.keys()) if detection_plugins else []
            
            stereo_plugins = self.model.get_available_plugins(ModuleType.STEREO_VISION)
            stereo_plugin_names = list(stereo_plugins.keys()) if stereo_plugins else []
            
            print(f"DEBUG: Detection plugins: {detection_plugin_names}")
            print(f"DEBUG: Stereo plugins: {stereo_plugin_names}")
            
            # Update the combined view with available plugins
            if hasattr(self.view, 'combined_view') and self.view.combined_view:
                self.view.combined_view.update_available_plugins(
                    detection_plugins=detection_plugin_names,
                    stereo_plugins=stereo_plugin_names
                )
                print(f" Updated combined view: {len(detection_plugin_names)} detection, {len(stereo_plugin_names)} stereo plugins")
            else:
                print(" Combined view not available")
            
        except Exception as e:
            print(f" Error updating combined plugins: {e}")
            import traceback
            traceback.print_exc()

    def on_calibration_complete(self, results: Dict[str, Any]):
        """Handle calibration completion and store results"""
        # Store calibration results for sharing
        if hasattr(self.calibration_controller, 'get_current_calibration_results'):
            self.shared_calibration_data = self.calibration_controller.get_current_calibration_results()
        
        self.view.root.after(0, lambda: self.view.show_calibration_results(results))
        self.view.root.after(0, lambda: self.view.update_status("Calibration completed successfully!"))
    
    def _handle_calibration_refresh_plugins(self):
        """Handle calibration plugin refresh and update view"""
        # First refresh plugins in the controller
        plugins = self.calibration_controller.refresh_plugins()
        
        # Then update the calibration view
        self._update_calibration_plugins()
        
        # Update status
        if hasattr(self.view, 'calibration_view') and self.view.calibration_view:
            self.view.calibration_view.update_plugin_status("Plugins refreshed")

    def _handle_calibration_load_plugin(self, plugin_name: str) -> bool:
        """Handle calibration plugin loading and update view"""
        success = self.calibration_controller.load_plugin(plugin_name)
        
        # Update view status based on result
        if hasattr(self.view, 'calibration_view') and self.view.calibration_view:
            if success:
                self.view.calibration_view.update_plugin_status(f" {plugin_name} loaded", "green")
            else:
                self.view.calibration_view.update_plugin_status(f" Failed to load {plugin_name}", "red")
        
        return success
    
    # Navigation handlers - switch between controllers
    def _handle_show_calibration(self):
        """Switch to calibration controller"""
        print("DEBUG: _handle_show_calibration() called")
        
        self._deactivate_current_controller()
        self.active_controller = self.calibration_controller
        self.calibration_controller.activate()
        
        print("DEBUG: About to show calibration tab")
        self.view.show_calibration_tab()
        print("DEBUG: Calibration tab shown")
        
        print("DEBUG: About to call _update_calibration_plugins()")
        self._update_calibration_plugins()
        print("DEBUG: Called _update_calibration_plugins()")
        
        self.view.update_status("Calibration interface opened")
        print("DEBUG: _handle_show_calibration() complete")
    
    def _handle_show_object_detection(self):
        """Switch to detection controller"""
        self._deactivate_current_controller()
        self.active_controller = self.detection_controller
        self.detection_controller.activate()
        
        self.view.show_object_detection_tab()
        self._update_detection_plugins()
        self.view.update_status("Object Detection interface opened")
    
    def _handle_show_plugin_manager(self):
        """Switch to plugin controller"""
        self._deactivate_current_controller()
        self.active_controller = self.plugin_controller
        self.plugin_controller.activate()
        
        self.view.show_plugin_tab()
        self._update_plugin_display()
        self.view.update_status("Plugin Manager opened")
    
    def _deactivate_current_controller(self):
        """Deactivate current controller"""
        if self.active_controller:
            self.active_controller.deactivate()
            self.active_controller = None
    
    def _handle_show_combined_detection_stereo(self):
        """Switch to combined detection + stereo controller"""
        print("DEBUG: _handle_show_combined_detection_stereo() called")
        
        self._deactivate_current_controller()
        self.active_controller = self.combined_controller
        self.combined_controller.activate()
        
        print("DEBUG: About to show combined tab")
        self.view.show_combined_tab()
        print("DEBUG: Combined tab shown")
        
        # FIXED: Update plugins when tab is activated (like other tabs do)
        print("DEBUG: About to call _update_combined_plugins()")
        self._update_combined_plugins()
        print("DEBUG: _update_combined_plugins() complete")
        
        self.view.update_status("Combined Detection + Stereo interface opened")
        print("DEBUG: _handle_show_combined_detection_stereo() complete")
        
    def _update_combined_plugins(self):
        """Update available plugins for combined processing"""
        try:
            # Get detection plugins
            detection_plugins = self.plugin_controller.get_plugins_by_type(ModuleType.OBJECT_DETECTION)
            detection_plugin_names = list(detection_plugins.keys()) if detection_plugins else []
            
            # Get stereo plugins  
            stereo_plugins = self.plugin_controller.get_plugins_by_type(ModuleType.STEREO_VISION)
            stereo_plugin_names = list(stereo_plugins.keys()) if stereo_plugins else []
            
            # Update the combined view with available plugins
            if hasattr(self.view, 'combined_view') and self.view.combined_view:
                self.view.combined_view.update_available_plugins(
                    detection_plugins=detection_plugin_names,
                    stereo_plugins=stereo_plugin_names
                )
                print(f" Updated combined view: {len(detection_plugin_names)} detection, {len(stereo_plugin_names)} stereo plugins")
            
        except Exception as e:
            print(f" Error updating combined plugins: {e}")
    
    # Update methods for views
    def _update_calibration_plugins(self) -> None:
        """Debug version to see exactly what's happening"""
        print("=" * 50)
        print("DEBUG: _update_calibration_plugins() called")
        
        # Check if view exists
        print(f"DEBUG: hasattr(view, 'calibration_view'): {hasattr(self.view, 'calibration_view')}")
        if hasattr(self.view, 'calibration_view'):
            print(f"DEBUG: calibration_view is not None: {self.view.calibration_view is not None}")
            
            # Check if the combo box exists
            if self.view.calibration_view and hasattr(self.view.calibration_view, 'plugin_combo'):
                print("DEBUG: plugin_combo exists")
                print(f"DEBUG: plugin_combo widget: {self.view.calibration_view.plugin_combo}")
            else:
                print(" DEBUG: plugin_combo does NOT exist")
        
        try:
            # Get plugins
            cal_plugins = self.model.get_available_plugins(ModuleType.CALIBRATION)
            plugin_names = list(cal_plugins.keys()) if cal_plugins else []
            print(f"DEBUG: plugin_names from model: {plugin_names}")
            
            # Try to update view
            if hasattr(self.view, 'calibration_view') and self.view.calibration_view:
                print("DEBUG: About to call update_plugin_list()")
                self.view.calibration_view.update_plugin_list(plugin_names)
                print("DEBUG: Called update_plugin_list() successfully")
            else:
                print(" DEBUG: Cannot update - calibration_view not ready")
                
        except Exception as e:
            print(f" DEBUG: Exception in _update_calibration_plugins: {e}")
            import traceback
            traceback.print_exc()
        
        print("=" * 50)
    
    def _update_detection_plugins(self):
        """Update detection plugins in view"""
        plugins = self.detection_controller.available_plugins
        self.view.update_detection_plugins(plugins)
    
    def _update_plugin_display(self):
        """Update plugin manager display"""
        plugins_data = self.plugin_controller.get_all_plugins()
        self.view.update_plugin_display(plugins_data)
    
    # Event handlers from specialized controllers
    def _handle_calibration_preview(self, left_id: int, right_id: int) -> bool:
        """Handle calibration preview start"""
        self.calibration_controller.set_cameras(left_id, right_id)
        return self.calibration_controller.start_preview()
    
    def on_calibration_complete(self, results: Dict[str, Any]):
        """Handle calibration completion"""
        self.view.root.after(0, lambda: self.view.show_calibration_results(results))
        self.view.root.after(0, lambda: self.view.update_status("Calibration completed successfully!"))
    
    def on_calibration_error(self, error_message: str):
        """Handle calibration error"""
        self.view.root.after(0, lambda: self.view.show_error("Calibration Failed", f"Calibration failed: {error_message}"))
    
    # Simple handlers
    def _handle_refresh_plugins(self):
        """Refresh all plugins"""
        success = self.plugin_controller.discover_plugins()
        if success:
            self._update_calibration_plugins()
            self._update_detection_plugins()
            self._update_stereo_plugins()
            self._update_combined_plugins() 
            self._update_plugin_display()
            self.view.update_status("Plugins refreshed successfully")
        else:
            self.view.show_error("Plugin Error", "Failed to refresh plugins")
    
    def _handle_show_camera_manager(self):
        """Show camera manager"""
        from views.camera_manager_view import CameraManagerDialog
        dialog = CameraManagerDialog(self.root, self.camera_controller.camera_service)
        dialog.show()
    
    def _handle_file_new(self):
        """Handle new file"""
        if self.model.create_new_document():
            self.view.set_content("")
            self.view.update_status("New document created")
    
    def _handle_file_open(self):
        """Handle file open"""
        filename = self.view.ask_open_filename("Open File")
        if filename and self.model.load_document(filename):
            self.view.set_content(self.model.get_document_content())
            self.view.update_status(f"Opened: {filename}")
    
    def _handle_file_save(self):
        """Handle file save"""
        filename = self.view.ask_save_filename("Save File")
        if filename and self.model.save_document(filename, self.view.get_content()):
            self.view.update_status(f"Saved: {filename}")
    
    def _handle_show_about(self):
        """Show about dialog"""
        self.view.show_info("About", "Modular Computer Vision Framework v2.0\nRefactored Multi-Controller Architecture")
    
    def _initialize_content(self):
        """Initialize welcome content"""
        welcome_content = (
            "Welcome to the Refactored Computer Vision Framework!\n\n"
            "Now featuring clean Multi-Controller Architecture:\n"
            "- MainController: Orchestrates the application\n"
            "- CameraController: Manages camera operations\n"
            "- CalibrationController: Handles calibration workflow\n"
            "- ObjectDetectionController: Manages detection plugins\n"
            "- PluginController: Handles plugin discovery\n\n"
            "This architecture provides better separation of concerns,\n"
            "easier testing, and cleaner code organization."
        )
        self.view.set_content(welcome_content)
        self.model.set_document_content(welcome_content)
    def _handle_show_stereo_vision(self):
        """Switch to stereo vision controller"""
        print("DEBUG: _handle_show_stereo_vision() called")
        
        self._deactivate_current_controller()
        self.active_controller = self.stereo_vision_controller
        self.stereo_vision_controller.activate()
        
        self.view.show_stereo_vision_tab()
        self._update_stereo_plugins()
        self.view.update_status("Stereo Vision interface opened")
    
    def _update_stereo_plugins(self) -> None:
        """Update stereo vision plugins in view"""
        try:
            stereo_plugins = self.model.get_available_plugins(ModuleType.STEREO_VISION)
            plugin_names = list(stereo_plugins.keys()) if stereo_plugins else []
            print(f"DEBUG: Stereo vision plugin names: {plugin_names}")
            
            if hasattr(self.view, 'stereo_vision_view') and self.view.stereo_vision_view:
                self.view.stereo_vision_view.update_plugin_list(plugin_names)
            else:
                print(" DEBUG: Cannot update - stereo_vision_view not ready")
                
        except Exception as e:
            print(f" DEBUG: Exception in _update_stereo_plugins: {e}")
            import traceback
            traceback.print_exc()

    def _handle_stereo_preview(self, left_id: int, right_id: int) -> bool:
        """Handle stereo vision preview start"""
        self.stereo_vision_controller.set_cameras(left_id, right_id)
        return self.stereo_vision_controller.start_preview()
    
    def _handle_window_closing(self):
        """Handle application closing"""
        # Cleanup all controllers
        self.calibration_controller.cleanup()
        self.detection_controller.cleanup()
        self.camera_controller.cleanup()
        self.stereo_vision_controller.cleanup()
        self.plugin_controller.cleanup()
        
        self.root.destroy()