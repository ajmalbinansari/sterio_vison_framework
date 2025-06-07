from typing import Dict, List, Type, Any
import logging
from abc import ABC, abstractmethod

from .decorators import ModuleInfo, ModuleType


class IModuleRegistry(ABC):
    """Interface for module registration and discovery"""
    
    @abstractmethod
    def register_module(self, module_info: ModuleInfo, module_class: Type) -> bool:
        pass
    
    @abstractmethod
    def get_available_modules(self, module_type: ModuleType) -> List[ModuleInfo]:
        pass
    
    @abstractmethod
    def create_module(self, module_name: str, config: Dict[str, Any]) -> Any:
        pass


class GlobalModuleRegistry(IModuleRegistry):
    """Global registry for framework modules"""
    
    _instance = None
    _modules: Dict[str, Dict[str, Any]] = {}
    
    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._initialized = False
        return cls._instance
    
    def __init__(self):
        if self._initialized:
            return
        
        self.logger = logging.getLogger(self.__class__.__name__)
        self._modules = {}
        self._initialized = True
        
        # Auto-discover modules
        self._discover_modules()
    
    def _discover_modules(self):
        """Discover and register modules automatically"""
        # Import all module packages to trigger registration decorators
        try:
            from ...modules.stereo_vision import SGBMStereoProcessor
            self.logger.info("Discovered stereo vision modules")
        except ImportError as e:
            self.logger.warning(f"Failed to import stereo vision modules: {e}")
        
        # Future: Add object detection, coordinate_3d, etc.
        
    def register_module(self, module_info: ModuleInfo, module_class: Type) -> bool:
        """Register a module with the framework"""
        try:
            if module_info.name in self._modules:
                self.logger.warning(f"Module {module_info.name} already registered, overwriting")
            
            self._modules[module_info.name] = {
                'info': module_info,
                'class': module_class
            }
            
            self.logger.info(f"Registered module: {module_info.name} ({module_info.module_type.value})")
            return True
            
        except Exception as e:
            self.logger.error(f"Failed to register module {module_info.name}: {e}")
            return False
    
    def get_available_modules(self, module_type: ModuleType = None) -> List[ModuleInfo]:
        """Get all available modules of a specific type"""
        modules = []
        
        for module_data in self._modules.values():
            module_info = module_data['info']
            if module_type is None or module_info.module_type == module_type:
                modules.append(module_info)
        
        return modules
    
    def create_module(self, module_name: str, config: Dict[str, Any]) -> Any:
        """Create instance of registered module"""
        if module_name not in self._modules:
            available = list(self._modules.keys())
            raise ValueError(f"Module '{module_name}' not found. Available: {available}")
        
        module_class = self._modules[module_name]['class']
        
        try:
            return module_class(config)
        except Exception as e:
            raise RuntimeError(f"Failed to create module '{module_name}': {e}")
    
    def list_modules(self) -> Dict[str, List[str]]:
        """List all modules by type"""
        modules_by_type = {}
        
        for module_data in self._modules.values():
            module_info = module_data['info']
            module_type = module_info.module_type.value
            
            if module_type not in modules_by_type:
                modules_by_type[module_type] = []
            
            modules_by_type[module_type].append(module_info.name)
        
        return modules_by_type


# Global registry instance
_global_registry = None

def get_global_registry() -> GlobalModuleRegistry:
    """Get the global module registry instance"""
    global _global_registry
    if _global_registry is None:
        _global_registry = GlobalModuleRegistry()
    return _global_registry


# Automatic registration handler
def auto_register_module(module_class):
    """Automatically register module if it has module info"""
    if hasattr(module_class, '_module_info'):
        registry = get_global_registry()
        registry.register_module(module_class._module_info, module_class)


# Update the register_module decorator to use auto-registration
# This would replace the decorator in decorators.py
def register_module(module_type: ModuleType, 
                   name: str, 
                   version: str = "1.0.0",
                   description: str = "",
                   author: str = "",
                   dependencies: List[str] = None):
    """
    Enhanced decorator for automatic module registration
    """
    def decorator(cls):
        from .decorators import ModuleInfo
        
        # Create module info
        module_info = ModuleInfo(
            name=name,
            version=version,
            module_type=module_type,
            class_path=f"{cls.__module__}.{cls.__name__}",
            description=description,
            author=author,
            dependencies=dependencies or [],
            config_schema=getattr(cls, 'CONFIG_SCHEMA', {})
        )
        
        # Store module info as class attribute
        cls._module_info = module_info
        
        # Auto-register with global registry
        auto_register_module(cls)
        
        return cls
    return decorator