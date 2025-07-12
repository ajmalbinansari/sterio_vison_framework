"""
Dedicated Plugin Management Controller
"""
from typing import Dict, Any, List
from .base_controller import BaseController
from models.plugin_system import ModuleType

class PluginController(BaseController):
    """Handles plugin discovery and management"""
    
    def __init__(self, model, main_controller=None):
        super().__init__(main_controller)
        self.model = model
        
    def initialize(self) -> bool:
        """Initialize plugin controller"""
        success = self.discover_plugins()
        print(f"🔧 DEBUG: Plugin controller initialized, discovery success: {success}")
        return success
    
    def cleanup(self) -> None:
        """Cleanup plugin resources"""
        # Cleanup would be handled by individual plugins
        pass
    
    def discover_plugins(self) -> bool:
        """Discover all plugins"""
        try:
            print("🔧 DEBUG: Starting main plugin discovery...")
            discovery_result = self.model.refresh_plugins()
            print(f"🔧 DEBUG: Main plugin discovery result: {discovery_result}")
            return discovery_result is not None
        except Exception as e:
            print(f"❌ Plugin discovery error: {e}")
            return False
    
    def get_all_plugins(self) -> Dict[str, Any]:
        """Get all available plugins"""
        return self.model.get_available_plugins()
    
    def get_plugins_by_type(self, module_type: ModuleType) -> Dict[str, Any]:
        """Get plugins by specific type"""
        return self.model.get_available_plugins(module_type)
    
    def get_statistics(self) -> Dict[str, Any]:
        """Get plugin statistics"""
        return self.model.get_plugin_statistics()
    
    def get_errors(self) -> Dict[str, Any]:
        """Get plugin errors"""
        return self.model.get_plugin_errors()