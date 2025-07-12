"""
Simplified Main Controller - Orchestrates other controllers
"""
import tkinter as tk
from typing import Dict, Any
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
        
        # Initialize specialized controllers
        camera_service = CameraService()
        self.camera_controller = CameraController(camera_service, self)
        self.calibration_controller = CalibrationController(self.model, self.camera_controller, self)
        self.detection_controller = ObjectDetectionController(self.model, self)
        self.plugin_controller = PluginController(self.model, self)
        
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
            'window_closing': self._handle_window_closing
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
        }
        
        # Detection callbacks
        detection_callbacks = {
            'refresh_plugins': lambda: self._update_detection_plugins(),
            'plugin_selected': lambda plugin: self.detection_controller.load_plugin(plugin),
            'detect_frame': lambda frame: self.detection_controller.detect_objects(frame),
            'update_detection_settings': lambda settings: self.detection_controller.update_settings(settings),
        }
        
        # Plugin callbacks
        plugin_callbacks = {
            'refresh_plugins': lambda: self.plugin_controller.discover_plugins(),
        }
        
        # Register with views
        self.view.register_calibration_callbacks(calibration_callbacks)
        self.view.register_detection_callbacks(detection_callbacks)
        self.view.register_plugin_callbacks(plugin_callbacks)
    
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
                self.view.calibration_view.update_plugin_status(f"✅ {plugin_name} loaded", "green")
            else:
                self.view.calibration_view.update_plugin_status(f"❌ Failed to load {plugin_name}", "red")
        
        return success
    
    # Navigation handlers - switch between controllers
    def _handle_show_calibration(self):
        """Switch to calibration controller"""
        print("🎯 DEBUG: _handle_show_calibration() called")
        
        self._deactivate_current_controller()
        self.active_controller = self.calibration_controller
        self.calibration_controller.activate()
        
        print("🎯 DEBUG: About to show calibration tab")
        self.view.show_calibration_tab()
        print("🎯 DEBUG: Calibration tab shown")
        
        print("🎯 DEBUG: About to call _update_calibration_plugins()")
        self._update_calibration_plugins()
        print("🎯 DEBUG: Called _update_calibration_plugins()")
        
        self.view.update_status("Calibration interface opened")
        print("🎯 DEBUG: _handle_show_calibration() complete")
    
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
    
    # Update methods for views
    def _update_calibration_plugins(self) -> None:
        """Debug version to see exactly what's happening"""
        print("=" * 50)
        print("🔧 DEBUG: _update_calibration_plugins() called")
        
        # Check if view exists
        print(f"🔧 DEBUG: hasattr(view, 'calibration_view'): {hasattr(self.view, 'calibration_view')}")
        if hasattr(self.view, 'calibration_view'):
            print(f"🔧 DEBUG: calibration_view is not None: {self.view.calibration_view is not None}")
            
            # Check if the combo box exists
            if self.view.calibration_view and hasattr(self.view.calibration_view, 'plugin_combo'):
                print("🔧 DEBUG: plugin_combo exists")
                print(f"🔧 DEBUG: plugin_combo widget: {self.view.calibration_view.plugin_combo}")
            else:
                print("❌ DEBUG: plugin_combo does NOT exist")
        
        try:
            # Get plugins
            cal_plugins = self.model.get_available_plugins(ModuleType.CALIBRATION)
            plugin_names = list(cal_plugins.keys()) if cal_plugins else []
            print(f"🔧 DEBUG: plugin_names from model: {plugin_names}")
            
            # Try to update view
            if hasattr(self.view, 'calibration_view') and self.view.calibration_view:
                print("🔧 DEBUG: About to call update_plugin_list()")
                self.view.calibration_view.update_plugin_list(plugin_names)
                print("🔧 DEBUG: Called update_plugin_list() successfully")
            else:
                print("❌ DEBUG: Cannot update - calibration_view not ready")
                
        except Exception as e:
            print(f"❌ DEBUG: Exception in _update_calibration_plugins: {e}")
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
    
    def _handle_window_closing(self):
        """Handle application closing"""
        # Cleanup all controllers
        self.calibration_controller.cleanup()
        self.detection_controller.cleanup()
        self.camera_controller.cleanup()
        self.plugin_controller.cleanup()
        
        self.root.destroy()