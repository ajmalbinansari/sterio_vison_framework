import pytest
import numpy as np
from datetime import datetime
from pathlib import Path
import tempfile

from src.modules.stereo_vision import SGBMStereoProcessor
from src.core.data_structures.image_data import StereoImagePair
from src.core.exceptions.base_exceptions import CalibrationError, ProcessingError


class TestSGBMStereoProcessor:
    """Test suite for SGBM Stereo Processor"""
    
    @pytest.fixture
    def default_config(self):
        """Default configuration for testing"""
        return {
            "algorithm": "SGBM",
            "block_size": 15,
            "num_disparities": 96,
            "min_disparity": 0,
            "uniqueness_ratio": 10,
            "speckle_window_size": 50,
            "speckle_range": 1,
            "disp12_max_diff": 1,
            "p1": 8,
            "p2": 32
        }
    
    @pytest.fixture
    def processor(self, default_config):
        """Create processor instance for testing"""
        return SGBMStereoProcessor(default_config)
    
    @pytest.fixture
    def dummy_stereo_pair(self):
        """Create dummy stereo image pair for testing"""
        # Create simple test images
        left_img = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
        right_img = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
        
        return StereoImagePair(
            left_image=left_img,
            right_image=right_img,
            timestamp=datetime.now(),
            image_id="test_001",
            metadata={"source": "test"}
        )
    
    def test_initialization(self, default_config):
        """Test processor initialization"""
        processor = SGBMStereoProcessor(default_config)
        
        assert processor.config == default_config
        assert not processor.is_calibrated
        assert processor.baseline_distance == 0.0
        assert processor.stereo_matcher is not None
    
    def test_config_validation(self):
        """Test configuration validation"""
        # Test with invalid block size
        invalid_config = {
            "block_size": 4,  # Must be odd and >= 5
            "num_disparities": 96
        }
        
        # Should still initialize but with corrected values
        processor = SGBMStereoProcessor(invalid_config)
        assert processor is not None
    
    def test_calibration_without_images(self, processor):
        """Test calibration with insufficient images"""
        with pytest.raises(CalibrationError):
            processor.calibrate_cameras([], (9, 6), 25.0)
    
    def test_rectification_without_calibration(self, processor, dummy_stereo_pair):
        """Test rectification without calibration"""
        with pytest.raises(CalibrationError):
            processor.rectify_images(dummy_stereo_pair)
    
    def test_save_load_calibration(self, processor):
        """Test calibration save/load functionality"""
        # Create fake calibration data
        processor._is_calibrated = True
        processor._camera_matrix_left = np.eye(3)
        processor._camera_matrix_right = np.eye(3)
        processor._distortion_left = np.zeros(5)
        processor._distortion_right = np.zeros(5)
        processor._rotation_matrix = np.eye(3)
        processor._translation_vector = np.array([100.0, 0.0, 0.0])
        processor._essential_matrix = np.eye(3)
        processor._fundamental_matrix = np.eye(3)
        processor._baseline_distance = 100.0
        processor._reprojection_error = 0.5
        
        with tempfile.NamedTemporaryFile(suffix='.yaml', delete=False) as f:
            temp_file = f.name
        
        try:
            # Test save
            success = processor.save_calibration(temp_file)
            assert success
            
            # Test load
            new_processor = SGBMStereoProcessor(processor.config)
            success = new_processor.load_calibration(temp_file)
            assert success
            assert new_processor.is_calibrated
            assert new_processor.baseline_distance == 100.0
            
        finally:
            Path(temp_file).unlink(missing_ok=True)
    
    def test_calibration_quality_metrics(self, processor):
        """Test calibration quality metrics"""
        # Without calibration
        metrics = processor.get_calibration_quality_metrics()
        assert metrics['reprojection_error'] == 0.0
        assert metrics['calibration_score'] == 0.0
        
        # With fake calibration
        processor._is_calibrated = True
        processor._reprojection_error = 0.3
        processor._baseline_distance = 120.0
        
        metrics = processor.get_calibration_quality_metrics()
        assert metrics['reprojection_error'] == 0.3
        assert metrics['calibration_score'] > 0.0
        assert metrics['baseline_accuracy'] > 0.0
    
    def test_invalid_disparity_handling(self, processor, dummy_stereo_pair):
        """Test handling of invalid disparity values"""
        # Create fake calibration
        processor._is_calibrated = True
        processor._Q_matrix = np.eye(4)
        
        from src.core.exceptions.base_exceptions import InvalidDisparityError
        
        with pytest.raises(InvalidDisparityError):
            processor.pixel_to_3d(100, 100, -1, dummy_stereo_pair)
        
        with pytest.raises(InvalidDisparityError):
            processor.pixel_to_3d(100, 100, 0, dummy_stereo_pair)
    
    def test_module_registration(self):
        """Test that the module is properly registered"""
        from src.core.registry.module_registry import get_global_registry
        
        registry = get_global_registry()
        modules = registry.get_available_modules()
        
        # Check if SGBM processor is registered
        sgbm_modules = [m for m in modules if m.name == "SGBM-Processor"]
        assert len(sgbm_modules) == 1
        
        sgbm_info = sgbm_modules[0]
        assert sgbm_info.version == "1.0.0"
        assert sgbm_info.module_type.value == "stereo_vision"
    
    def test_module_creation_from_registry(self, default_config):
        """Test creating module instance from registry"""
        from src.core.registry.module_registry import get_global_registry
        
        registry = get_global_registry()
        
        # Create module through registry
        processor = registry.create_module("SGBM-Processor", default_config)
        
        assert isinstance(processor, SGBMStereoProcessor)
        assert processor.config == default_config
    
    @pytest.mark.integration
    def test_full_stereo_pipeline_simulation(self, processor):
        """Integration test: simulate full stereo pipeline"""
        # This would require actual stereo images for a real test
        # For now, we test the pipeline structure
        
        # 1. Check initial state
        assert not processor.is_calibrated
        
        # 2. Simulate calibration (would need real images)
        # processor.calibrate_cameras(calibration_images, (9, 6), 25.0)
        
        # 3. Simulate rectification and disparity computation
        # rectified = processor.rectify_images(test_pair)
        # disparity = processor.compute_disparity(rectified)
        # point_cloud = processor.generate_point_cloud(disparity, rectified)
        
        # For now, just verify the pipeline methods exist and are callable
        assert hasattr(processor, 'calibrate_cameras')
        assert hasattr(processor, 'rectify_images')
        assert hasattr(processor, 'compute_disparity')
        assert hasattr(processor, 'generate_point_cloud')
        assert hasattr(processor, 'pixel_to_3d')