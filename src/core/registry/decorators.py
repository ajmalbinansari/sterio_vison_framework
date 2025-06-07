from src.core.data_structures.enums import ModuleType
from typing import List, Dict, Any
from dataclasses import dataclass





@dataclass
class ModuleInfo:
    """Module metadata"""
    name: str
    version: str
    module_type: ModuleType
    class_path: str
    description: str
    author: str
    dependencies: List[str]
    config_schema: Dict[str, Any]


def register_module(module_type: ModuleType, 
                   name: str, 
                   version: str = "1.0.0",
                   description: str = "",
                   author: str = "",
                   dependencies: List[str] = None):
    """
    Decorator for automatic module registration
    
    Usage:
        @register_module(ModuleType.STEREO_VISION, "SGBM-Processor", "1.0.0")
        class SGBMStereoProcessor(IStereoVisionProcessor):
            pass
    """
    def decorator(cls):
        # Store module info as class attribute for later registration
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
        
        cls._module_info = module_info
        
        from .module_registry import get_global_registry
        registry = get_global_registry()
        registry.register_module(module_info, cls)
        
        return cls
    return decorator