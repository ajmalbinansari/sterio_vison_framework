"""
Dedicated Object Detection Controller
"""
import numpy as np
from typing import List, Dict, Any, Optional
from .base_controller import BaseController
from models.plugin_system import ModuleType

class ObjectDetectionController(BaseController):
    """Handles object detection workflow and plugin management"""
    
    def __init__(self, model, main_controller=None):
        super().__init__(main_controller)
        self.model = model
        
        # Detection state
        self.plugin_instance = None
        self.current_plugin = None
        self.available_plugins = []
        
    def initialize(self) -> bool:
        """Initialize detection controller"""
        self.refresh_plugins()
        return True
    
    def cleanup(self) -> None:
        """Cleanup detection resources"""
        if self.plugin_instance and hasattr(self.plugin_instance, 'cleanup'):
            self.plugin_instance.cleanup()
    
    def refresh_plugins(self) -> List[str]:
        """Refresh available detection plugins"""
        try:
            od_plugins = self.model.get_available_plugins(ModuleType.OBJECT_DETECTION)
            self.available_plugins = list(od_plugins.keys()) if od_plugins else []
            print(f"🔍 Detection plugins: {self.available_plugins}")
            return self.available_plugins
        except Exception as e:
            print(f"❌ Error refreshing detection plugins: {e}")
            return []
    
    def load_plugin(self, plugin_name: str, config: Dict[str, Any] = None) -> bool:
        """Load specific detection plugin"""
        try:
            if not config:
                config = {
                    'confidence_threshold': 0.5,
                    'target_classes': [39],  # bottle
                    'device': 'auto'
                }
            
            instance_id = self.model.load_plugin(ModuleType.OBJECT_DETECTION, plugin_name, config)
            
            if instance_id:
                self.plugin_instance = self.model.plugin_system.get_loaded_plugin(instance_id)
                self.current_plugin = plugin_name
                
                if hasattr(self.plugin_instance, 'warmup'):
                    self.plugin_instance.warmup(3)
                
                return True
            return False
            
        except Exception as e:
            print(f"❌ Error loading detection plugin: {e}")
            return False
    
    def detect_objects(self, frame: np.ndarray) -> List:
        """Detect objects in frame"""
        if not self.plugin_instance:
            return []
        
        try:
            # Convert BGR to RGB
            frame_rgb = frame[:, :, ::-1]
            detection_set = self.plugin_instance.detect_objects(frame_rgb)
            
            if detection_set and detection_set.detections:
                return detection_set.detections
            return []
            
        except Exception as e:
            print(f"❌ Detection error: {e}")
            return []
    
    def update_settings(self, settings: Dict[str, Any]) -> None:
        """Update detection settings"""
        if not self.plugin_instance:
            return
        
        try:
            if 'confidence_threshold' in settings:
                self.plugin_instance.set_confidence_threshold(settings['confidence_threshold'])
            
            if 'target_classes' in settings:
                self.plugin_instance.set_target_classes(settings['target_classes'])
                
        except Exception as e:
            print(f"❌ Error updating settings: {e}")