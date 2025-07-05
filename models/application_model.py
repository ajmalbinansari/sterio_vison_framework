"""
Enhanced application model with plugin system integration
"""
from pathlib import Path
from typing import Optional, List, Dict, Any
from abc import ABC, abstractmethod
from .plugin_system import PluginDiscoveryModel, ModuleType

class IApplicationModel(ABC):
    """Interface for application model"""
    
    @abstractmethod
    def create_new_document(self) -> bool:
        pass
    
    @abstractmethod
    def load_document(self, filepath: str) -> bool:
        pass
    
    @abstractmethod
    def save_document(self, filepath: str, content: str) -> bool:
        pass
    
    @abstractmethod
    def get_document_content(self) -> str:
        pass
    
    @abstractmethod
    def set_document_content(self, content: str) -> None:
        pass

class ApplicationModel(IApplicationModel):
    """Enhanced application model with plugin system"""
    
    def __init__(self):
        # Document management
        self._document_content: str = ""
        self._current_file: Optional[str] = None
        self._is_modified: bool = False
        self._settings: Dict[str, Any] = {
            "auto_save": True,
            "theme": "default",
            "font_size": 12,
            "plugins_directory": "plugins"
        }
        
        # Plugin system
        self.plugin_system = PluginDiscoveryModel(self._settings["plugins_directory"])
        self._last_plugin_discovery: Optional[Dict[str, Any]] = None
    
    # Document methods (existing functionality)
    def create_new_document(self) -> bool:
        try:
            self._document_content = ""
            self._current_file = None
            self._is_modified = False
            return True
        except Exception:
            return False
    
    def load_document(self, filepath: str) -> bool:
        try:
            with open(filepath, 'r', encoding='utf-8') as file:
                self._document_content = file.read()
                self._current_file = filepath
                self._is_modified = False
                return True
        except Exception:
            return False
    
    def save_document(self, filepath: str, content: str) -> bool:
        try:
            with open(filepath, 'w', encoding='utf-8') as file:
                file.write(content)
                self._current_file = filepath
                self._document_content = content
                self._is_modified = False
                return True
        except Exception:
            return False
    
    def get_document_content(self) -> str:
        return self._document_content
    
    def set_document_content(self, content: str) -> None:
        self._document_content = content
        self._is_modified = True
    
    # Plugin system methods (new functionality)
    def refresh_plugins(self) -> Dict[str, Any]:
        """Discover plugins and return results"""
        self._last_plugin_discovery = self.plugin_system.discover_plugins()
        return self._last_plugin_discovery
    
    def get_available_plugins(self, module_type: Optional[ModuleType] = None) -> Dict[str, Any]:
        """Get available plugins, optionally filtered by type"""
        if module_type:
            plugins = self.plugin_system.get_plugins_by_type(module_type)
            return {name: self.plugin_system.get_plugin_info(module_type, name) 
                   for name in plugins.keys()}
        else:
            result = {}
            for mtype in ModuleType:
                plugins = self.plugin_system.get_plugins_by_type(mtype)
                result[mtype.value] = {
                    name: self.plugin_system.get_plugin_info(mtype, name) 
                    for name in plugins.keys()
                }
            return result
    
    def load_plugin(self, module_type: ModuleType, plugin_name: str, 
                   config: Dict[str, Any] = None) -> Optional[str]:
        """Load a plugin and return instance ID"""
        return self.plugin_system.load_plugin(module_type, plugin_name, config)
    
    def unload_plugin(self, instance_id: str) -> bool:
        """Unload a plugin"""
        return self.plugin_system.unload_plugin(instance_id)
    
    def get_plugin_statistics(self) -> Dict[str, Any]:
        """Get plugin system statistics"""
        return self.plugin_system.get_discovery_statistics()
    
    def get_plugin_errors(self) -> Dict[str, Any]:
        """Get plugin discovery and validation errors"""
        return {
            "discovery_errors": self.plugin_system.discovery_errors,
            "validation_errors": self.plugin_system.validation_errors
        }
    
    # Properties (existing)
    @property
    def current_file(self) -> Optional[str]:
        return self._current_file
    
    @property
    def is_modified(self) -> bool:
        return self._is_modified
    
    @property
    def settings(self) -> Dict[str, Any]:
        return self._settings.copy()
    
    def update_setting(self, key: str, value: Any) -> None:
        self._settings[key] = value
        # Update plugin system if plugins directory changed
        if key == "plugins_directory":
            self.plugin_system.plugins_root = Path(value)