import click
import logging
from pathlib import Path

from ....core.registry.module_registry import get_global_registry


@click.command()
@click.option('--config-file', type=click.Path(exists=True), 
              help='Configuration file for stereo processor')
@click.option('--calibration-dir', type=click.Path(exists=True),
              help='Directory containing calibration images')
@click.option('--output-dir', type=click.Path(), default='results',
              help='Output directory for results')
@click.option('--module-name', default='SGBM-Processor',
              help='Name of stereo module to use')
def test_stereo(config_file, calibration_dir, output_dir, module_name):
    """Test stereo vision module functionality"""
    
    logging.basicConfig(level=logging.INFO)
    logger = logging.getLogger(__name__)
    
    # Get registry and create module
    registry = get_global_registry()
    
    try:
        # Load configuration
        if config_file:
            import yaml
            with open(config_file, 'r') as f:
                config = yaml.safe_load(f)
        else:
            config = {
                "algorithm": "SGBM",
                "block_size": 15,
                "num_disparities": 96
            }
        
        # Create stereo processor
        logger.info(f"Creating stereo module: {module_name}")
        processor = registry.create_module(module_name, config)
        
        # Test basic functionality
        logger.info("Testing module basic functionality...")
        assert not processor.is_calibrated
        logger.info("✅ Module created successfully")
        
        # If calibration directory provided, run calibration test
        if calibration_dir:
            calibration_path = Path(calibration_dir)
            logger.info(f"Testing calibration with images from: {calibration_path}")
            
            # Import the helper function
            from ....examples.basic_framework_usage.stereo_vision_only import load_calibration_images
            
            try:
                calibration_images = load_calibration_images(calibration_path)
                logger.info(f"Found {len(calibration_images)} calibration image pairs")
                
                if len(calibration_images) >= 10:
                    # Run calibration
                    success = processor.calibrate_cameras(
                        calibration_images=calibration_images,
                        chessboard_size=(9, 6),
                        square_size=25.0
                    )
                    
                    if success:
                        logger.info("✅ Calibration successful!")
                        
                        # Save calibration
                        output_path = Path(output_dir)
                        output_path.mkdir(parents=True, exist_ok=True)
                        
                        calibration_file = output_path / "test_calibration.yaml"
                        processor.save_calibration(str(calibration_file))
                        logger.info(f"✅ Calibration saved to: {calibration_file}")
                        
                        # Show metrics
                        metrics = processor.get_calibration_quality_metrics()
                        logger.info("📊 Quality Metrics:")
                        logger.info(f"   Reprojection Error: {metrics['reprojection_error']:.4f}")
                        logger.info(f"   Baseline Distance: {processor.baseline_distance:.2f} mm")
                    else:
                        logger.error("❌ Calibration failed")
                else:
                    logger.warning(f"Not enough calibration images: {len(calibration_images)}")
                    
            except Exception as e:
                logger.error(f"Calibration test failed: {e}")
        
        logger.info("🎉 Stereo module test completed successfully!")
        
    except Exception as e:
        logger.error(f"❌ Test failed: {e}")
        raise click.ClickException(str(e))


if __name__ == '__main__':
    test_stereo()