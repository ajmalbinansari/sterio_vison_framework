# models/plugin_system.py - SIMPLIFIED FOR OBJECT DETECTION ONLY
"""
Simplified plugin discovery system focused on object detection
"""
from typing import Dict, List, Type, Optional, Any, Tuple
from pathlib import Path
import importlib.util
import inspect
import traceback
import sys
from enum import Enum
from dataclasses import dataclass, field
from abc import ABC, abstractmethod
from datetime import datetime

from src.core.interfaces.calibration import ICalibrationModule
from src.core.interfaces.stereo_vision import IStereoVisionProcessor

# Fix import paths
current_dir = Path(__file__).parent.parent
if str(current_dir) not in sys.path:
    sys.path.insert(0, str(current_dir))

try:
    from src.core.interfaces.object_detection import (
        IObjectDetector, IBoundingBoxDetector, ISegmentationDetector
    )
    from src.core.interfaces.calibration import ICalibrationModule
    from src.core.data_structures.detection_data import DetectionSet
    from src.core.interfaces.stereo_vision import IStereoVisionProcessor
    INTERFACES_AVAILABLE = True
    print("Successfully imported both object detection and calibration interfaces")
except ImportError as e:
    print(f"Could not import interfaces: {e}")
    
    # Placeholder classes
    class IObjectDetector: 
        def detect_objects(self, image): pass
        def load_model(self, path): pass
        def set_confidence_threshold(self, threshold): pass
        def set_target_classes(self, classes): pass
        def get_performance_metrics(self): return {}
        @property
        def supported_detection_types(self): return []
        @property
        def model_info(self): return {}
        def warmup(self, iterations=5): pass
        
    class IBoundingBoxDetector(IObjectDetector): pass 
    class ISegmentationDetector(IObjectDetector): 
        def get_mask_threshold(self): return 0.5
        def set_mask_threshold(self, threshold): pass
    
    class ICalibrationModule:  
        def calibrate(self, input): pass
        def detect_pattern(self, image, pattern): pass
        def validate_calibration(self, results, images): return {}
        def get_supported_patterns(self): return []
    
    class IStereoVisionProcessor:  # FIXED: Add all required methods
        def calibrate_cameras(self, images, chessboard_size, square_size): pass
        def load_calibration(self, calibration_file): pass
        def save_calibration(self, output_file): pass
        def rectify_images(self, image_pair): pass
        def compute_disparity(self, calibrated_pair): pass
        def get_depth_map(self, disparity_map): pass
        def triangulate_points(self, left_points, right_points): pass
        def get_performance_metrics(self): return {}
        def set_disparity_parameters(self, params): pass
        def validate_calibration(self, test_images): return {}
        def get_disparity_parameters(self): return {}
        def is_calibrated(self): return False
        
    class DetectionSet: pass
    INTERFACES_AVAILABLE = False


class ModuleType(Enum):
    """Supported module types - BOTH object detection AND calibration"""
    OBJECT_DETECTION = "object_detection"
    CALIBRATION = "calibration"
    STEREO_VISION = "stereo_vision" 


@dataclass
class PluginMetadata:
    """Plugin metadata for both object detection and calibration"""
    name: str
    version: str
    description: str
    author: str
    module_type: ModuleType
    implementation_type: str = "default"  # bbox, segmentation, opencv, etc.
    dependencies: List[str] = field(default_factory=list)
    license: str = "MIT"
    supported_formats: List[str] = field(default_factory=list)
    hardware_requirements: Dict[str, Any] = field(default_factory=dict)
    model_types: List[str] = field(default_factory=list)
    performance_specs: Dict[str, Any] = field(default_factory=dict)
    config_schema: Dict[str, Any] = field(default_factory=dict)


@dataclass 
class PluginInfo:
    """Complete plugin information"""
    metadata: PluginMetadata
    plugin_class: Type
    file_path: str
    is_loaded: bool = False
    load_error: Optional[str] = None
    validation_errors: List[str] = field(default_factory=list)
    discovery_timestamp: datetime = field(default_factory=datetime.now)


class PluginDiscoveryModel:
    """Plugin Discovery System - BOTH Object Detection AND Calibration"""
    
    def __init__(self, plugins_root: str = "plugins"):
        self.plugins_root = Path(plugins_root)
        
        self.MODULE_INTERFACES = {
            ModuleType.OBJECT_DETECTION: IObjectDetector,
            ModuleType.CALIBRATION: ICalibrationModule, 
            ModuleType.STEREO_VISION: IStereoVisionProcessor,
        }
        
        self.available_plugins: Dict[ModuleType, Dict[str, PluginInfo]] = {
            ModuleType.OBJECT_DETECTION: {},
            ModuleType.CALIBRATION: {} , 
            ModuleType.STEREO_VISION: {}
        }
        
        # Active plugin instances
        self.loaded_plugins: Dict[str, Any] = {}
        
        # Discovery statistics and errors
        self.discovery_errors: Dict[str, str] = {}
        self.validation_errors: Dict[str, List[str]] = {}
        self.last_discovery_time: Optional[datetime] = None
        self.discovery_count: int = 0
        
        # Performance tracking
        self.plugin_performance: Dict[str, Dict[str, float]] = {}
        
        # Ensure plugins directory exists
        self._ensure_plugins_directory()
    
    def _ensure_plugins_directory(self) -> None:
        """Create both object detection AND calibration plugins directories"""
        # Object detection directory
        od_dir = self.plugins_root / "object_detection"
        od_dir.mkdir(parents=True, exist_ok=True)
        
        od_init = od_dir / "__init__.py"
        if not od_init.exists():
            od_init.write_text("# Object Detection Plugin module\n")
        
        cal_dir = self.plugins_root / "calibration"
        cal_dir.mkdir(parents=True, exist_ok=True)
        
        cal_init = cal_dir / "__init__.py"
        if not cal_init.exists():
            cal_init.write_text("# Calibration Plugin module\n")
            
        sv_dir = self.plugins_root / "stereo_vision"
        sv_dir.mkdir(parents=True, exist_ok=True)
        
        sv_init = sv_dir / "__init__.py"
        if not sv_init.exists():
            sv_init.write_text("# Stereo Vision Plugin module\n")
        
        print(f"Plugin directories ensured: {od_dir}, {cal_dir}, {sv_dir}")
    
    def discover_plugins(self) -> Dict[str, Any]:
        """Discover BOTH object detection AND calibration plugins"""
        print("Starting plugin discovery for object detection, calibration, and stereo vision...")
        
        self.available_plugins = {
            ModuleType.OBJECT_DETECTION: {},
            ModuleType.CALIBRATION: {} ,
            ModuleType.STEREO_VISION: {}
        }
        self.discovery_errors.clear()
        self.validation_errors.clear()
        
        total_found = 0
        total_errors = 0
        
        for module_type in [ModuleType.OBJECT_DETECTION, ModuleType.CALIBRATION, ModuleType.STEREO_VISION]:
            module_dir = self.plugins_root / module_type.value
            print(f"🔍 Scanning {module_type.value} plugins in {module_dir}...")
            
            if module_dir.exists():
                if INTERFACES_AVAILABLE:
                    found_count, error_count = self._discover_plugins_with_validation(module_dir, module_type)
                else:
                    found_count, error_count = self._discover_plugins_basic(module_dir, module_type)
                
                total_found += found_count
                total_errors += error_count
                print(f"{module_type.value}: {found_count} plugins found, {error_count} errors")
            else:
                print(f"Directory not found: {module_dir}")
        
        # Update discovery metadata
        self.last_discovery_time = datetime.now()
        self.discovery_count += 1
        
        # Get plugins found by type
        plugins_by_type = {}
        for module_type in [ModuleType.OBJECT_DETECTION, ModuleType.CALIBRATION, ModuleType.STEREO_VISION]:
            plugins_found = list(self.available_plugins[module_type].keys())
            plugins_by_type[module_type.value] = plugins_found
        
        discovery_summary = {
            "total_plugins_found": total_found,
            "total_errors": total_errors,
            "discovery_time": self.last_discovery_time.strftime("%Y-%m-%d %H:%M:%S"),
            "discovery_count": self.discovery_count,
            "interfaces_available": INTERFACES_AVAILABLE,
            "plugins_by_type": plugins_by_type
        }
        
        print(f"🎉 Plugin discovery complete: {total_found} total plugins found, {total_errors} errors")
        print(f"📊 Object Detection: {len(plugins_by_type['object_detection'])} plugins")
        print(f"📊 Calibration: {len(plugins_by_type['calibration'])} plugins")
        print(f"📊 Stereo Vision: {len(plugins_by_type.get('stereo_vision', []))} plugins")
        return discovery_summary

    def _discover_plugins_basic(self, module_dir: Path, module_type: ModuleType) -> Tuple[int, int]:
        """Basic plugin discovery for any module type when interfaces aren't available"""
        found_count = 0
        error_count = 0
        
        for plugin_file in module_dir.rglob("*.py"):
            if plugin_file.name.startswith("__"):
                continue
            
            try:
                plugin_name = plugin_file.stem.replace("_plugin", "")
                metadata = PluginMetadata(
                    name=plugin_name,
                    version="1.0.0",
                    description=f"{module_type.value} plugin: {plugin_file.name}",
                    author="Unknown",
                    module_type=module_type,
                    implementation_type="unknown"
                )
                
                plugin_info = PluginInfo(
                    metadata=metadata,
                    plugin_class=None,
                    file_path=str(plugin_file),
                    validation_errors=["Interfaces not available - using basic discovery"]
                )
                
                self.available_plugins[module_type][plugin_name] = plugin_info
                found_count += 1
                print(f"📁 Found {module_type.value} plugin file: {plugin_file.name}")
                
            except Exception as e:
                error_count += 1
                print(f"❌ Error processing {plugin_file}: {e}")
        
        return found_count, error_count
    
    def _discover_plugins_with_validation(self, module_dir: Path, module_type: ModuleType) -> Tuple[int, int]:
        """Discover plugins with validation for specific module type"""
        expected_interface = self.MODULE_INTERFACES.get(module_type)
        if not expected_interface:
            print(f"No interface defined for {module_type}")
            return 0, 1
        
        found_count = 0
        error_count = 0
        
        for plugin_file in module_dir.rglob("*.py"):
            if plugin_file.name.startswith("__"):
                continue
            
            try:
                plugin_classes = self._load_plugins_from_file(plugin_file, expected_interface)
                
                for plugin_class in plugin_classes:
                    plugin_info = self._create_plugin_info(plugin_class, str(plugin_file), module_type)
                    
                    if plugin_info.validation_errors:
                        self.validation_errors[plugin_info.metadata.name] = plugin_info.validation_errors
                        error_count += 1
                        print(f"Validation errors for {plugin_info.metadata.name}: {plugin_info.validation_errors}")
                    else:
                        self.available_plugins[module_type][plugin_info.metadata.name] = plugin_info
                        found_count += 1
                        print(f"Discovered {module_type.value} plugin: {plugin_info.metadata.name} ({plugin_info.metadata.implementation_type})")
                    
            except Exception as e:
                error_msg = f"Error loading {plugin_file}: {str(e)}"
                self.discovery_errors[str(plugin_file)] = error_msg
                error_count += 1
                print(f"❌ Error loading {plugin_file}: {e}")
        
        return found_count, error_count
    
    def _load_plugins_from_file(self, file_path: Path, expected_interface: Type) -> List[Type]:
        """Load plugin classes from file"""
        module_name = f"plugin_{file_path.stem}_{id(file_path)}"
        
        spec = importlib.util.spec_from_file_location(module_name, file_path)
        if not spec or not spec.loader:
            raise ImportError(f"Could not load module spec from {file_path}")
        
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        
        plugin_classes = []
        for name, obj in inspect.getmembers(module, inspect.isclass):
            if (issubclass(obj, expected_interface) and 
                obj != expected_interface and 
                not inspect.isabstract(obj)):
                plugin_classes.append(obj)
        
        if not plugin_classes:
            raise ValueError(f"No plugin classes found implementing {expected_interface.__name__}")
        
        return plugin_classes
    
    def _create_plugin_info(self, plugin_class: Type, file_path: str, expected_module_type: ModuleType) -> PluginInfo:
        """Create PluginInfo with validation for specific module type"""
        validation_errors = []
        metadata = None
        
        try:
            temp_instance = plugin_class({})
            
            if hasattr(temp_instance, 'metadata'):
                metadata = temp_instance.metadata
                
                if not isinstance(metadata, PluginMetadata):
                    validation_errors.append("metadata property must return PluginMetadata instance")
                elif metadata.module_type != expected_module_type:
                    validation_errors.append(f"Module type must be {expected_module_type.value}, got {metadata.module_type.value}")
            else:
                plugin_name = plugin_class.__name__.lower().replace('plugin', '')
                metadata = PluginMetadata(
                    name=plugin_name,
                    version="1.0.0",
                    description=f"Auto-generated metadata for {plugin_class.__name__}",
                    author="Unknown",
                    module_type=expected_module_type
                )
                validation_errors.append("Plugin should implement metadata property")
            
            if expected_module_type == ModuleType.OBJECT_DETECTION:
                required_methods = ['load_model', 'detect_objects', 'set_confidence_threshold', 'set_target_classes', 'get_performance_metrics']
            elif expected_module_type == ModuleType.CALIBRATION:
                required_methods = ['calibrate', 'detect_pattern', 'validate_calibration', 'get_supported_patterns']
            elif expected_module_type == ModuleType.STEREO_VISION: 
                required_methods = ['calibrate_cameras', 'load_calibration', 'save_calibration', 'rectify_images', 'compute_disparity']
            else:
                required_methods = []
            
            for method_name in required_methods:
                if not hasattr(temp_instance, method_name):
                    validation_errors.append(f"Missing required method: {method_name}")
                elif not callable(getattr(temp_instance, method_name)):
                    validation_errors.append(f"Method {method_name} is not callable")
            
        except Exception as e:
            validation_errors.append(f"Cannot instantiate plugin: {str(e)}")
            metadata = PluginMetadata(
                name=plugin_class.__name__,
                version="unknown",
                description="Error during metadata extraction",
                author="unknown", 
                module_type=expected_module_type
            )
        
        return PluginInfo(
            metadata=metadata,
            plugin_class=plugin_class,
            file_path=file_path,
            validation_errors=validation_errors
        )
    
    def _group_by_implementation(self, plugins: Dict[str, PluginInfo]) -> Dict[str, List[str]]:
        """Group plugins by implementation type"""
        implementations = {}
        for plugin_name, plugin_info in plugins.items():
            impl_type = plugin_info.metadata.implementation_type
            if impl_type not in implementations:
                implementations[impl_type] = []
            implementations[impl_type].append(plugin_name)
        return implementations
    
    # Plugin query methods
    def get_plugins_by_type(self, module_type: ModuleType) -> Dict[str, PluginInfo]:
        """Get plugins by type - now supports both OD and calibration"""
        return self.available_plugins.get(module_type, {}).copy()
    
    def get_plugins_by_implementation(self, module_type: ModuleType, implementation_type: str) -> Dict[str, PluginInfo]:
        """Get plugins filtered by implementation type"""
        all_plugins = self.get_plugins_by_type(module_type)
        return {
            name: info for name, info in all_plugins.items()
            if info.metadata.implementation_type == implementation_type
        }
    
    def get_plugin_info(self, module_type: ModuleType, plugin_name: str) -> Optional[PluginInfo]:
        """Get detailed information about a specific plugin"""
        plugins = self.get_plugins_by_type(module_type)
        return plugins.get(plugin_name)
    
    def list_available_implementations(self, module_type: ModuleType) -> Dict[str, List[str]]:
        """List available implementations grouped by type"""
        plugins = self.get_plugins_by_type(module_type)
        return self._group_by_implementation(plugins)
    
    def search_plugins(self, query: str, module_type: Optional[ModuleType] = None) -> List[PluginInfo]:
        """Search plugins by name, description, or author"""
        results = []
        query_lower = query.lower()
        
        plugins_to_search = (
            self.available_plugins.get(module_type, {}) if module_type 
            else self.available_plugins[ModuleType.OBJECT_DETECTION]
        )
        
        for plugin_info in plugins_to_search.values():
            metadata = plugin_info.metadata
            if (query_lower in metadata.name.lower() or
                query_lower in metadata.description.lower() or
                query_lower in metadata.author.lower()):
                results.append(plugin_info)
        
        return results
    
    # Plugin lifecycle management
    def load_plugin(self, module_type: ModuleType, plugin_name: str, config: Dict[str, Any] = None) -> Optional[str]:
        """Load and initialize a plugin instance"""
        plugin_info = self.get_plugin_info(module_type, plugin_name)
        if not plugin_info or not plugin_info.plugin_class:
            print(f"Plugin not found or not loadable: {plugin_name}")
            return None
        
        if plugin_info.validation_errors:
            print(f"Cannot load plugin with validation errors: {plugin_info.validation_errors}")
            return None
        
        try:
            plugin_instance = plugin_info.plugin_class(config or {})
            
            if hasattr(plugin_instance, 'initialize'):
                if not plugin_instance.initialize(config or {}):
                    print(f"Plugin initialization failed: {plugin_name}")
                    return None
            
            instance_id = f"{module_type.value}_{plugin_name}_{id(plugin_instance)}"
            self.loaded_plugins[instance_id] = plugin_instance
            plugin_info.is_loaded = True
            plugin_info.load_error = None
            
            print(f"Loaded plugin: {plugin_name} -> {instance_id}")
            return instance_id
            
        except Exception as e:
            error_msg = f"Error loading plugin {plugin_name}: {str(e)}"
            print(f"{error_msg}")
            plugin_info.load_error = error_msg
            return None
    
    def get_loaded_plugin(self, instance_id: str) -> Optional[Any]:
        """Get a loaded plugin instance by ID"""
        return self.loaded_plugins.get(instance_id)
    
    def unload_plugin(self, instance_id: str) -> bool:
        """Unload a plugin instance and cleanup resources"""
        if instance_id not in self.loaded_plugins:
            return False
        
        try:
            plugin_instance = self.loaded_plugins[instance_id]
            
            if hasattr(plugin_instance, 'cleanup'):
                plugin_instance.cleanup()
            
            del self.loaded_plugins[instance_id]
            
            # Update plugin info
            for plugin_info in self.available_plugins[ModuleType.OBJECT_DETECTION].values():
                if plugin_info.is_loaded and hasattr(plugin_info.plugin_class, '__name__'):
                    if instance_id.find(plugin_info.metadata.name) != -1:
                        plugin_info.is_loaded = False
                        break
            
            print(f"Unloaded plugin: {instance_id}")
            return True
            
        except Exception as e:
            print(f"Error unloading plugin {instance_id}: {e}")
            return False
    
    def reload_plugin(self, module_type: ModuleType, plugin_name: str) -> bool:
        """Reload a plugin (useful for development)"""
        # Find and unload existing instances
        instances_to_remove = []
        for instance_id in self.loaded_plugins.keys():
            if instance_id.find(plugin_name) != -1:
                instances_to_remove.append(instance_id)
        
        for instance_id in instances_to_remove:
            self.unload_plugin(instance_id)
        
        # Re-discover just this plugin
        plugin_info = self.get_plugin_info(module_type, plugin_name)
        if plugin_info:
            try:
                plugin_file = Path(plugin_info.file_path)
                if plugin_file.exists():
                    if plugin_name in self.available_plugins[module_type]:
                        del self.available_plugins[module_type][plugin_name]
                    
                    expected_interface = self.MODULE_INTERFACES.get(module_type)
                    if expected_interface:
                        plugin_classes = self._load_plugins_from_file(plugin_file, expected_interface)
                        for plugin_class in plugin_classes:
                            new_plugin_info = self._create_plugin_info(plugin_class, str(plugin_file))
                            if not new_plugin_info.validation_errors:
                                self.available_plugins[module_type][new_plugin_info.metadata.name] = new_plugin_info
                                print(f"Reloaded plugin: {plugin_name}")
                                return True
            except Exception as e:
                print(f"Error reloading plugin {plugin_name}: {e}")
        
        return False
    
    # Statistics and monitoring
    def get_discovery_statistics(self) -> Dict[str, Any]:
        """Get comprehensive plugin discovery and usage statistics"""
        od_plugins = self.available_plugins[ModuleType.OBJECT_DETECTION]
        total_available = len(od_plugins)
        total_loaded = len(self.loaded_plugins)
        total_errors = len(self.discovery_errors) + len(self.validation_errors)
        
        implementations = self._group_by_implementation(od_plugins)
        loaded_count = sum(1 for info in od_plugins.values() if info.is_loaded)
        error_count = sum(1 for info in od_plugins.values() if info.validation_errors)
        
        module_details = {
            "object_detection": {
                "total_plugins": len(od_plugins),
                "loaded_plugins": loaded_count,
                "error_plugins": error_count,
                "implementations": implementations,
                "plugin_names": list(od_plugins.keys())
            }
        }
        
        return {
            "total_available": total_available,
            "total_loaded": total_loaded,
            "total_errors": total_errors,
            "last_discovery": self.last_discovery_time.isoformat() if self.last_discovery_time else None,
            "discovery_count": self.discovery_count,
            "interfaces_available": INTERFACES_AVAILABLE,
            "plugins_root": str(self.plugins_root),
            "module_details": module_details,
            "loaded_instances": list(self.loaded_plugins.keys())
        }
    
    def get_plugin_errors(self) -> Dict[str, Any]:
        """Get all plugin discovery and validation errors"""
        return {
            "discovery_errors": self.discovery_errors.copy(),
            "validation_errors": self.validation_errors.copy(),
            "total_error_count": len(self.discovery_errors) + len(self.validation_errors)
        }
    
    def get_performance_summary(self) -> Dict[str, Any]:
        """Get performance summary of loaded plugins"""
        performance_data = {}
        
        for instance_id, plugin_instance in self.loaded_plugins.items():
            try:
                if hasattr(plugin_instance, 'get_performance_metrics'):
                    metrics = plugin_instance.get_performance_metrics()
                    performance_data[instance_id] = metrics
            except Exception as e:
                performance_data[instance_id] = {"error": str(e)}
        
        return performance_data
    
    def export_plugin_manifest(self) -> Dict[str, Any]:
        """Export complete plugin manifest for external tools"""
        manifest = {
            "framework_version": "1.0.0",
            "export_timestamp": datetime.now().isoformat(),
            "discovery_stats": self.get_discovery_statistics(),
            "modules": {}
        }
        
        od_plugins = self.available_plugins[ModuleType.OBJECT_DETECTION]
        module_manifest = {
            "interface": "IObjectDetector",
            "plugins": {}
        }
        
        for plugin_name, plugin_info in od_plugins.items():
            metadata = plugin_info.metadata
            module_manifest["plugins"][plugin_name] = {
                "metadata": {
                    "name": metadata.name,
                    "version": metadata.version,
                    "description": metadata.description,
                    "author": metadata.author,
                    "implementation_type": metadata.implementation_type,
                    "dependencies": metadata.dependencies,
                    "license": metadata.license,
                    "model_types": metadata.model_types
                },
                "file_path": plugin_info.file_path,
                "is_loaded": plugin_info.is_loaded,
                "has_errors": bool(plugin_info.validation_errors),
                "validation_errors": plugin_info.validation_errors
            }
        
        manifest["modules"]["object_detection"] = module_manifest
        return manifest
    
    def clear_all_plugins(self) -> None:
        """Clear all plugins and reset the system"""
        instance_ids = list(self.loaded_plugins.keys())
        for instance_id in instance_ids:
            self.unload_plugin(instance_id)
        
        self.available_plugins = {ModuleType.OBJECT_DETECTION: {}}
        self.discovery_errors.clear()
        self.validation_errors.clear()
        self.plugin_performance.clear()
        
        print("Cleared all plugins and reset plugin system")