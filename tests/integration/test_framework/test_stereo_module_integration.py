import pytest
from pathlib import Path
import tempfile

from src.core.registry.module_registry import get_global_registry
from src.modules.stereo_vision import SGBMStereoProcessor


class TestStereoModuleIntegration:
    """Integration tests for stereo module with framework"""
    
    def test_module_discovery(self):
        """Test that stereo modules are automatically discovered"""
        registry = get_global_registry()
        
        stereo_modules = registry.get_available_modules()
        module_names = [m.name for m in stereo_modules]
        
        assert "SGBM-Processor" in module_names
    
    def test_module_factory_creation(self):
        """Test creating modules through the factory pattern"""
        registry = get_global_registry()
        
        config = {
            "algorithm": "SGBM",
            "block_size": 15,
            "num_disparities": 96
        }
        
        # Create module through registry
        processor = registry.create_module("SGBM-Processor", config)
        
        assert isinstance(processor, SGBMStereoProcessor)
        assert processor.config["algorithm"] == "SGBM"
    
    def test_module_listing(self):
        """Test listing modules by type"""
        registry = get_global_registry()
        
        modules_by_type = registry.list_modules()
        
        assert "stereo_vision" in modules_by_type
        assert "SGBM-Processor" in modules_by_type["stereo_vision"]
    
    def test_configuration_schema_validation(self):
        """Test that module configuration schemas are properly defined"""
        registry = get_global_registry()
        
        modules = registry.get_available_modules()
        sgbm_module = next(m for m in modules if m.name == "SGBM-Processor")
        
        # Check that config schema exists and has expected fields
        schema = sgbm_module.config_schema
        assert isinstance(schema, dict)
        assert len(schema) > 0  # Should have configuration schema