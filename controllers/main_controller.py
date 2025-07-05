# controllers/main_controller.py (updated)
"""
Enhanced main controller with plugin management and object detection
"""
import tkinter as tk
import numpy as np
from typing import Optional, List, Dict, Any
from models.application_model import ApplicationModel, IApplicationModel
from models.plugin_system import ModuleType
from src.core.services.camera_service import CameraService, CameraAccessMode, CameraConfig
from views.main_view import MainView, IMainView

class MainController:
    """Enhanced main controller with plugin management and object detection"""
    
    def __init__(self, root: tk.Tk):
        self.root = root
        self.model: IApplicationModel = ApplicationModel()
        self.view: IMainView = MainView(root)
        
        # NEW: Initialize Camera Service
        self.camera_service = CameraService()
        
        self._register_view_callbacks()
        self.view.setup_ui()
        
        # Initialize application
        self._initialize_application()
    
    def _register_view_callbacks(self) -> None:
        """Register callbacks for view events"""
        callbacks = {
            # File operations
            'file_new': self._handle_file_new,
            'file_open': self._handle_file_open,
            'file_save': self._handle_file_save,
            
            'show_camera_manager': self._handle_show_camera_manager,
            'camera_settings': self._handle_camera_settings,
            'start_calibration': self._handle_start_calibration,
            
            # Object Detection operations
            'show_object_detection': self._handle_show_object_detection,
            'detection_settings': self._handle_detection_settings,
            'detection_plugin_selected': self._handle_detection_plugin_selected,
            'detection_started': self._handle_detection_started,
            'detection_stopped': self._handle_detection_stopped,
            'detect_frame': self._handle_detect_frame,
            'update_detection_settings': self._handle_update_detection_settings,
            
            # Plugin operations
            'refresh_plugins': self._handle_refresh_plugins,
            'load_plugin': self._handle_load_plugin,
            'show_plugin_manager': self._handle_show_plugin_manager,
            'plugin_settings': self._handle_plugin_settings,
            'plugin_double_click': self._handle_plugin_double_click,
            
            
            # Other operations
            'show_about': self._handle_show_about,
            'show_settings': self._handle_show_settings,
            'content_changed': self._handle_content_changed,
            'window_closing': self._handle_window_closing
        }
        
        for event, callback in callbacks.items():
            self.view.register_callback(event, callback)
    
    def _initialize_application(self) -> None:
        """Initialize application with welcome content and discover plugins"""
        welcome_content = (
            "Welcome to the Enhanced Modular Computer Vision Framework!\n\n"
            "This application features:\n"
            "- MVC Architecture with proper separation of concerns\n"
            "- Plugin-based modular system\n"
            "- Centralized Camera Service\n"
            "- Support for Object Detection, Stereo Vision, and Calibration\n"
            "- Hot-swappable plugin discovery\n\n"
            "Camera Service Status:\n"
            f"- Available cameras: {len(self.camera_service.available_cameras)}\n"
            f"- Discovered: {self.camera_service.available_cameras}\n\n"
            "Click 'Refresh Plugins' to discover available modules.\n"
            "Go to the Plugin Manager tab to see all discovered plugins.\n"
            "Use Camera Manager to manage camera access for different modules."
        )
        self.view.set_content(welcome_content)
        self.model.set_document_content(welcome_content)
        
        # Initial plugin discovery
        self._handle_refresh_plugins()
        
        camera_status = self.camera_service.get_camera_status()
        self.view.update_status(
            f"Ready - {camera_status['available_cameras']} cameras available, "
            f"{camera_status['active_cameras']} active"
        )
    def _handle_show_camera_manager(self) -> None:
        """Show camera manager dialog"""
        from views.camera_manager_view import CameraManagerDialog
        
        dialog = CameraManagerDialog(self.root, self.camera_service)
        dialog.show()
    
    def _handle_camera_settings(self) -> None:
        """Show camera service settings"""
        camera_status = self.camera_service.get_camera_status()
        
        info_text = f"Camera Service Status:\n\n"
        info_text += f"Available cameras: {camera_status['available_cameras']}\n"
        info_text += f"Active cameras: {camera_status['active_cameras']}\n"
        info_text += f"Streaming active: {camera_status['streaming_active']}\n"
        info_text += f"Exclusive owner: {camera_status['exclusive_owner'] or 'None'}\n"
        info_text += f"Active consumers: {', '.join(camera_status['active_consumers']) or 'None'}\n\n"
        
        info_text += "Camera Details:\n"
        for camera in camera_status['camera_details']:
            info_text += f"  Camera {camera['id']}: {camera['resolution']} @ {camera['fps']:.1f}fps"
            if camera['in_use']:
                info_text += f" (in use by {camera['exclusive_owner'] or 'shared'})"
            info_text += "\n"
        
        if camera_status['frame_rates']:
            info_text += f"\nCurrent FPS:\n"
            for camera_id, fps in camera_status['frame_rates'].items():
                info_text += f"  Camera {camera_id}: {fps} fps\n"
        
        self.view.show_info("Camera Service Status", info_text)
    
    def _handle_start_calibration(self) -> None:
        """Start calibration workflow"""
        # Check if we have enough cameras for stereo calibration
        available_cameras = self.camera_service.get_available_cameras()
        
        if len(available_cameras) < 2:
            self.view.show_error("Insufficient Cameras", 
                                "Stereo calibration requires at least 2 cameras.\n"
                                f"Found: {len(available_cameras)} cameras")
            return
        
        # Load calibration plugin
        calibration_plugins = self.model.get_available_plugins(ModuleType.CALIBRATION)
        
        if not calibration_plugins:
            self.view.show_error("No Calibration Plugin", 
                                "No calibration plugins found.\n"
                                "Please install a calibration plugin first.")
            return
        
        # Get first available calibration plugin
        plugin_name = next(iter(calibration_plugins.keys()))
        
        try:
            # Load calibration plugin with camera service access
            instance_id = self.model.load_plugin(ModuleType.CALIBRATION, plugin_name, {
                'camera_service': self.camera_service  # Pass camera service to plugin
            })
            
            if instance_id:
                self.view.show_info("Calibration Started", 
                                   f"Calibration plugin '{plugin_name}' loaded successfully.\n"
                                   f"Instance ID: {instance_id}\n\n"
                                   "The calibration plugin now has access to the camera service.")
                
                # Update status
                self.view.update_status(f"Calibration active - Plugin: {plugin_name}")
            else:
                self.view.show_error("Plugin Load Error", 
                                   f"Failed to load calibration plugin: {plugin_name}")
                
        except Exception as e:
            self.view.show_error("Calibration Error", f"Error starting calibration: {str(e)}")
    
    def get_camera_service(self) -> CameraService:
        """Get the camera service instance (for plugins)"""
        return self.camera_service
    
    # Object Detection handlers
    def _handle_show_object_detection(self) -> None:
        """Handle showing object detection interface"""
        self.view.show_object_detection_tab()
        self._update_detection_plugins()
        self.view.update_status("Object Detection interface opened")
    
    def _handle_detection_settings(self) -> None:
        """Handle detection settings"""
        settings = self.view.get_detection_settings()
        info_text = "Current Detection Settings:\n\n"
        for key, value in settings.items():
            info_text += f"{key}: {value}\n"
        
        self.view.show_info("Detection Settings", info_text)
    
    def _handle_detection_plugin_selected(self, plugin_name: str) -> None:
        """Handle detection plugin selection with proper configuration"""
        print(f"🔍 DEBUG: Controller handling plugin selection: {plugin_name}")
        try:
            # Load the selected plugin with bottle detection config
            config = {
                'confidence_threshold': 0.3,  # Lower threshold for testing
                'target_classes': [39],       # COCO class 39 = bottle
                'max_objects': 10,
                'device': 'auto'
            }
            print(f"🔍 DEBUG: Loading plugin with config: {config}")
            
            plugin_instance_id = self.model.load_plugin(
                ModuleType.OBJECT_DETECTION, 
                plugin_name,
                config
            )
            
            if plugin_instance_id:
                self.current_detection_plugin = plugin_name
                self.detection_plugin_instance = self.model.plugin_system.get_loaded_plugin(plugin_instance_id)
                
                # Warm up the plugin
                if hasattr(self.detection_plugin_instance, 'warmup'):
                    print("🔍 DEBUG: Warming up plugin...")
                    self.detection_plugin_instance.warmup(3)
                
                self.view.update_status(f"Detection plugin loaded: {plugin_name}")
                print(f"✅ DEBUG: Plugin loaded successfully: {plugin_name}")
            else:
                self.view.show_error("Plugin Error", f"Failed to load plugin: {plugin_name}")
                print(f"❌ DEBUG: Failed to load plugin: {plugin_name}")
                
        except Exception as e:
            error_msg = f"Error loading plugin {plugin_name}: {str(e)}"
            print(f"❌ DEBUG: {error_msg}")
            import traceback
            traceback.print_exc()
            self.view.show_error("Plugin Error", error_msg)
    
    def _handle_detection_started(self, plugin_name: str, camera_id: int) -> None:
        """Handle detection start"""
        if self.detection_plugin_instance:
            self.view.update_status(f"Detection started: {plugin_name} on Camera {camera_id}")
        else:
            self.view.show_error("Detection Error", "No detection plugin loaded")
    
    def _handle_detection_stopped(self) -> None:
        """Handle detection stop"""
        self.view.update_status("Detection stopped")
    
    def _handle_detect_frame(self, frame: np.ndarray) -> List:
        """Handle frame detection request with debug"""
        if not self.detection_plugin_instance:
            print("⚠️ DEBUG: No detection plugin instance loaded")
            return []
        
        try:
            print(f"🔍 DEBUG: Processing frame shape: {frame.shape}")
            
            # Convert BGR to RGB for detection
            frame_rgb = frame[:, :, ::-1]
            
            # Run detection
            print("🔍 DEBUG: Running detection...")
            detection_set = self.detection_plugin_instance.detect_objects(frame_rgb)
            
            if detection_set and detection_set.detections:
                print(f"✅ DEBUG: Detection successful - found {len(detection_set.detections)} objects")
                for i, det in enumerate(detection_set.detections):
                    print(f"  Detection {i}: {det.class_name} ({det.confidence:.3f})")
                return detection_set.detections
            else:
                print("🔍 DEBUG: No detections found")
                return []
                
        except Exception as e:
            print(f"❌ DEBUG: Detection error: {e}")
            import traceback
            traceback.print_exc()
            return []

    def _handle_update_detection_settings(self, settings: Dict[str, Any]) -> None:
        """Update detection plugin settings"""
        if not self.detection_plugin_instance:
            print("⚠️ DEBUG: No plugin instance to update settings")
            return
        
        try:
            print(f"🔍 DEBUG: Updating plugin settings: {settings}")
            
            # Update confidence threshold
            if 'confidence_threshold' in settings:
                self.detection_plugin_instance.set_confidence_threshold(settings['confidence_threshold'])
            
            # Update target classes
            if 'target_classes' in settings:
                self.detection_plugin_instance.set_target_classes(settings['target_classes'])
            
            print("✅ DEBUG: Plugin settings updated")
            
        except Exception as e:
            print(f"❌ DEBUG: Error updating plugin settings: {e}")
    
    def _update_detection_plugins(self) -> None:
        """Update available detection plugins in the view"""
        try:
            # Get object detection plugins - this returns Dict[str, PluginInfo] directly
            od_plugins = self.model.get_available_plugins(ModuleType.OBJECT_DETECTION)
            
            print(f"🔍 DEBUG: od_plugins = {od_plugins}")
            print(f"🔍 DEBUG: od_plugins type = {type(od_plugins)}")
            print(f"🔍 DEBUG: od_plugins keys = {list(od_plugins.keys()) if od_plugins else 'None'}")
            
            # Fix: get_available_plugins(ModuleType.OBJECT_DETECTION) returns the plugins directly
            plugin_names = list(od_plugins.keys()) if od_plugins else []
            
            print(f"🔍 DEBUG: plugin_names = {plugin_names}")
            
            # Update the view
            self.view.update_detection_plugins(plugin_names)
            print(f"✅ Updated detection plugins in dropdown: {plugin_names}")
            
        except Exception as e:
            print(f"❌ Error updating detection plugins: {e}")
            import traceback
            traceback.print_exc()
            self.view.update_detection_plugins([])
    
    # File operations (existing)
    def _handle_file_new(self) -> None:
        """Handle new file creation"""
        if self.model.create_new_document():
            self.view.set_content("")
            self.view.update_status("New document created")
        else:
            self.view.show_error("Error", "Could not create new document")
    
    def _handle_file_open(self) -> None:
        """Handle file opening"""
        filename = self.view.ask_open_filename("Open File")
        if filename:
            if self.model.load_document(filename):
                content = self.model.get_document_content()
                self.view.set_content(content)
                self.view.update_status(f"Opened: {filename}")
            else:
                self.view.show_error("Error", f"Could not open file: {filename}")
    
    def _handle_file_save(self) -> None:
        """Handle file saving"""
        filename = self.view.ask_save_filename("Save File")
        if filename:
            content = self.view.get_content()
            if self.model.save_document(filename, content):
                self.view.update_status(f"Saved: {filename}")
            else:
                self.view.show_error("Error", f"Could not save file: {filename}")
    
    # Plugin operations (existing)
    def _handle_refresh_plugins(self) -> None:
        """Handle plugin discovery/refresh"""
        self.view.update_status("Discovering plugins...")
        
        try:
            # Discover plugins
            discovery_result = self.model.refresh_plugins()
            
            # Get plugin data for display
            plugins_data = self.model.get_available_plugins()
            
            # Update views
            self.view.update_plugin_display(plugins_data)
            self._update_detection_plugins()
            
            # Update status
            stats = self.model.get_plugin_statistics()
            status_msg = (f"Plugin discovery complete: {stats['total_available']} plugins found, "
                         f"{stats['total_errors']} errors")
            self.view.update_status(status_msg)
            
            # Show summary info
            if discovery_result:
                summary = f"Plugin Discovery Results:\n"
                summary += f"Total plugins found: {discovery_result['total_plugins_found']}\n"
                summary += f"Total errors: {discovery_result['total_errors']}\n\n"
                summary += "Plugins by type:\n"
                for plugin_type, plugins in discovery_result['plugins_by_type'].items():
                    summary += f"  {plugin_type}: {len(plugins)} plugins\n"
                
                self.view.show_info("Plugin Discovery Complete", summary)
                
        except Exception as e:
            self.view.show_error("Plugin Discovery Error", f"Error discovering plugins: {str(e)}")
            self.view.update_status("Plugin discovery failed")
    
    def _handle_load_plugin(self) -> None:
        """Handle plugin loading"""
        self.view.show_info("Load Plugin", "Plugin loading dialog would open here.\n"
                           "Select a plugin from the tree and configure its parameters.")
    
    def _handle_show_plugin_manager(self) -> None:
        """Handle showing plugin manager"""
        self.view.show_plugin_tab()
        self.view.update_status("Switched to Plugin Manager")
    
    def _handle_plugin_settings(self) -> None:
        """Handle plugin settings"""
        stats = self.model.get_plugin_statistics()
        errors = self.model.get_plugin_errors()
        
        info_text = f"Plugin System Statistics:\n\n"
        info_text += f"Total Available: {stats['total_available']}\n"
        info_text += f"Total Loaded: {stats['total_loaded']}\n"
        info_text += f"Total Errors: {stats['total_errors']}\n"
        info_text += f"Last Discovery: {stats['last_discovery']}\n\n"
        
        info_text += "Plugins by Type:\n"
        for plugin_type, count in stats.get('module_details', {}).items():
            if isinstance(count, dict):
                info_text += f"  {plugin_type}: {count.get('total_plugins', 0)}\n"
        
        if errors['discovery_errors'] or errors['validation_errors']:
            info_text += f"\nErrors:\n"
            for error_file, error_msg in errors['discovery_errors'].items():
                info_text += f"  {error_file}: {error_msg}\n"
        
        self.view.show_info("Plugin System Info", info_text)
    
    def _handle_plugin_double_click(self, item_id: str) -> None:
        """Handle double-click on plugin"""
        self.view.show_info("Plugin Details", f"Plugin details for {item_id} would be shown here.\n"
                           "This would include configuration options, dependencies, etc.")
    
    # Other handlers (existing)
    def _handle_show_about(self) -> None:
        """Show about dialog"""
        self.view.show_info("About", 
                           "Modular Computer Vision Framework v1.0\n"
                           "Built with Python, Tkinter, and MVC pattern\n"
                           "Featuring hot-swappable plugin architecture\n"
                           "Real-time object detection with YOLOv8")
    
    def _handle_show_settings(self) -> None:
        """Show settings dialog"""
        settings = self.model.settings
        info_text = "Application Settings:\n\n"
        for key, value in settings.items():
            info_text += f"{key}: {value}\n"
        
        self.view.show_info("Settings", info_text)
    
    def _handle_content_changed(self) -> None:
        """Handle content change"""
        content = self.view.get_content()
        self.model.set_document_content(content)
    
    def _handle_window_closing(self) -> None:
        """Handle application closing"""
        if self.model.is_modified:
            # Could add save confirmation dialog here
            pass
        self.camera_service.cleanup()
        self.root.destroy()