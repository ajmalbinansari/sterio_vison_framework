#!/usr/bin/env python3
"""
Diagnostic script to debug stereo vision plugin discovery issues
Run this script to check your stereo vision plugin setup
"""

import sys
from pathlib import Path
import importlib.util

def check_stereo_vision_plugins():
    """Check stereo vision plugin files and imports"""
    
    print("🔍 STEREO VISION PLUGIN DIAGNOSTIC")
    print("=" * 50)
    
    # 1. Check directory structure
    print("\n1. CHECKING DIRECTORY STRUCTURE:")
    plugins_dir = Path("plugins")
    stereo_dir = plugins_dir / "stereo_vision"
    
    print(f"   plugins/ exists: {plugins_dir.exists()}")
    print(f"   plugins/stereo_vision/ exists: {stereo_dir.exists()}")
    
    if stereo_dir.exists():
        py_files = list(stereo_dir.glob("*.py"))
        print(f"   Python files found: {len(py_files)}")
        for f in py_files:
            print(f"     - {f.name}")
    else:
        print("   ❌ plugins/stereo_vision/ directory not found!")
        return
    
    # 2. Check interface import
    print("\n2. CHECKING INTERFACE IMPORT:")
    try:
        from src.core.interfaces.stereo_vision import IStereoVisionProcessor
        print("   ✅ IStereoVisionProcessor imported successfully")
    except ImportError as e:
        print(f"   ❌ Failed to import IStereoVisionProcessor: {e}")
        return
    
    # 3. Check specific plugin files
    print("\n3. CHECKING PLUGIN FILES:")
    expected_plugins = [
        "bm_stereo_plugin.py",
        "sgbm_stereo_plugin.py"
    ]
    
    for plugin_file in expected_plugins:
        plugin_path = stereo_dir / plugin_file
        print(f"\n   Checking {plugin_file}:")
        print(f"     File exists: {plugin_path.exists()}")
        
        if plugin_path.exists():
            # Try to load the module
            try:
                module_name = f"debug_{plugin_file.replace('.py', '')}"
                spec = importlib.util.spec_from_file_location(module_name, plugin_path)
                if spec and spec.loader:
                    module = importlib.util.module_from_spec(spec)
                    spec.loader.exec_module(module)
                    print("     ✅ Module loads successfully")
                    
                    # Look for plugin classes
                    classes = []
                    for name, obj in module.__dict__.items():
                        if (isinstance(obj, type) and 
                            hasattr(obj, '__bases__') and
                            any('IStereoVisionProcessor' in str(base) for base in obj.__bases__)):
                            classes.append(name)
                    
                    print(f"     Plugin classes found: {classes}")
                    
                    # Try to instantiate
                    if classes:
                        try:
                            plugin_class = getattr(module, classes[0])
                            instance = plugin_class({})
                            print("     ✅ Plugin instantiates successfully")
                            
                            # Check metadata
                            if hasattr(instance, 'metadata'):
                                metadata = instance.metadata
                                print(f"     Plugin name: {metadata.name}")
                                print(f"     Module type: {metadata.module_type}")
                            else:
                                print("     ⚠️  No metadata property found")
                                
                        except Exception as e:
                            print(f"     ❌ Failed to instantiate plugin: {e}")
                else:
                    print("     ❌ Could not create module spec")
                    
            except Exception as e:
                print(f"     ❌ Failed to load module: {e}")
    
    # 4. Check plugin system integration
    print("\n4. CHECKING PLUGIN SYSTEM INTEGRATION:")
    try:
        from models.plugin_system import PluginDiscoveryModel, ModuleType
        discovery = PluginDiscoveryModel()
        
        print("   ✅ Plugin discovery system imported")
        print(f"   ModuleType.STEREO_VISION: {ModuleType.STEREO_VISION}")
        print(f"   Available interfaces: {list(discovery.MODULE_INTERFACES.keys())}")
        
        # Try discovery
        print("\n   Running plugin discovery...")
        results = discovery.discover_plugins()
        
        stereo_plugins = discovery.get_plugins_by_type(ModuleType.STEREO_VISION)
        print(f"   Stereo vision plugins found: {len(stereo_plugins)}")
        for name, info in stereo_plugins.items():
            print(f"     - {name}: {info.metadata.description}")
            if info.validation_errors:
                print(f"       Errors: {info.validation_errors}")
        
    except Exception as e:
        print(f"   ❌ Plugin system integration failed: {e}")
        import traceback
        traceback.print_exc()
    
    print("\n" + "=" * 50)
    print("DIAGNOSTIC COMPLETE")

if __name__ == "__main__":
    check_stereo_vision_plugins()