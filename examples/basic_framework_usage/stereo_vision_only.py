"""
Example: Using the framework for stereo vision research only
Demonstrates how researchers can use just the stereo vision module
"""

import cv2
import numpy as np
from pathlib import Path
from datetime import datetime
import logging

# Framework imports
from src.core.data_structures.image_data import StereoImagePair
from src.modules.stereo_vision import SGBMStereoProcessor
from src.utils.file_operations.image_loader import load_stereo_pair


def setup_logging():
    """Setup logging configuration"""
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )


def load_calibration_images(calibration_dir: Path) -> list:
    """Load calibration image pairs from directory"""
    calibration_images = []
    
    # Assuming image pairs are named: left_01.jpg, right_01.jpg, etc.
    left_images = sorted(calibration_dir.glob("left_*.jpg"))
    
    for left_path in left_images:
        # Find corresponding right image
        right_path = calibration_dir / left_path.name.replace("left_", "right_")
        
        if right_path.exists():
            # Load images
            left_img = cv2.imread(str(left_path))
            right_img = cv2.imread(str(right_path))
            
            if left_img is not None and right_img is not None:
                # Convert BGR to RGB (OpenCV loads as BGR)
                left_img = cv2.cvtColor(left_img, cv2.COLOR_BGR2RGB)
                right_img = cv2.cvtColor(right_img, cv2.COLOR_BGR2RGB)
                
                # Create stereo pair
                stereo_pair = StereoImagePair(
                    left_image=left_img,
                    right_image=right_img,
                    timestamp=datetime.now(),
                    image_id=left_path.stem,
                    metadata={"source": "calibration"}
                )
                
                calibration_images.append(stereo_pair)
    
    return calibration_images


def main():
    """Main example function"""
    setup_logging()
    logger = logging.getLogger(__name__)
    
    # Configuration for SGBM processor
    sgbm_config = {
        "algorithm": "SGBM",
        "block_size": 15,
        "num_disparities": 96,
        "min_disparity": 0,
        "uniqueness_ratio": 10,
        "speckle_window_size": 50,
        "speckle_range": 1,
        "disp12_max_diff": 1,
        "p1": 8,
        "p2": 32,
        "prefilter_cap": 63,
        "mode": "SGBM"
    }
    
    # Create stereo processor instance
    logger.info("Initializing SGBM Stereo Processor...")
    stereo_processor = SGBMStereoProcessor(sgbm_config)
    
    # Setup paths
    data_dir = Path("data")
    calibration_dir = data_dir / "calibration"
    results_dir = data_dir / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    
    # 1. Camera Calibration
    logger.info("=== Camera Calibration Phase ===")
    
    if calibration_dir.exists():
        calibration_images = load_calibration_images(calibration_dir)
        
        if len(calibration_images) >= 10:
            logger.info(f"Found {len(calibration_images)} calibration image pairs")
            
            # Perform calibration
            success = stereo_processor.calibrate_cameras(
                calibration_images=calibration_images,
                chessboard_size=(9, 6),  # Inner corners
                square_size=25.0  # 25mm squares
            )
            
            if success:
                logger.info("✅ Calibration successful!")
                
                # Save calibration
                calibration_file = results_dir / "stereo_calibration.yaml"
                stereo_processor.save_calibration(str(calibration_file))
                logger.info(f"💾 Calibration saved to {calibration_file}")
                
                # Display quality metrics
                metrics = stereo_processor.get_calibration_quality_metrics()
                logger.info("📊 Calibration Quality Metrics:")
                logger.info(f"   Reprojection Error: {metrics['reprojection_error']:.4f} pixels")
                logger.info(f"   Calibration Score: {metrics['calibration_score']:.3f}")
                logger.info(f"   Baseline Distance: {stereo_processor.baseline_distance:.2f} mm")
            else:
                logger.error("❌ Calibration failed!")
                return
        else:
            logger.warning(f"Not enough calibration images ({len(calibration_images)}), trying to load existing calibration...")
            
            # Try to load existing calibration
            calibration_file = results_dir / "stereo_calibration.yaml"
            if calibration_file.exists():
                success = stereo_processor.load_calibration(str(calibration_file))
                if success:
                    logger.info("✅ Loaded existing calibration")
                else:
                    logger.error("❌ Failed to load calibration")
                    return
            else:
                logger.error("❌ No calibration available")
                return
    else:
        logger.error(f"❌ Calibration directory not found: {calibration_dir}")
        return
    
    # 2. Test Stereo Processing
    logger.info("\n=== Stereo Processing Test ===")
    
    # Load a test stereo pair
    test_dir = data_dir / "test_images"
    if test_dir.exists():
        test_pairs = list(test_dir.glob("left_*.jpg"))
        
        if test_pairs:
            test_left = test_pairs[0]
            test_right = test_dir / test_left.name.replace("left_", "right_")
            
            if test_right.exists():
                # Load test images
                left_img = cv2.imread(str(test_left))
                right_img = cv2.imread(str(test_right))
                
                left_img = cv2.cvtColor(left_img, cv2.COLOR_BGR2RGB)
                right_img = cv2.cvtColor(right_img, cv2.COLOR_BGR2RGB)
                
                test_pair = StereoImagePair(
                    left_image=left_img,
                    right_image=right_img,
                    timestamp=datetime.now(),
                    image_id="test_001",
                    metadata={"source": "test"}
                )
                
                logger.info("🔄 Processing test stereo pair...")
                
                # Rectify images
                rectified_pair = stereo_processor.rectify_images(test_pair)
                logger.info("✅ Images rectified")
                
                # Compute disparity
                disparity = stereo_processor.compute_disparity(rectified_pair)
                logger.info(f"✅ Disparity computed (range: {np.min(disparity):.1f} to {np.max(disparity):.1f})")
                
                # Generate point cloud
                point_cloud = stereo_processor.generate_point_cloud(disparity, rectified_pair)
                logger.info(f"✅ Point cloud generated with {len(point_cloud)} points")
                
                # Test 3D coordinate calculation
                # Pick center pixel
                h, w = disparity.shape
                center_u, center_v = w // 2, h // 2
                center_disparity = disparity[center_v, center_u]
                
                if center_disparity > 0:
                    point_3d = stereo_processor.pixel_to_3d(
                        center_u, center_v, center_disparity, rectified_pair
                    )
                    logger.info(f"✅ Center point 3D coordinates: ({point_3d.x:.1f}, {point_3d.y:.1f}, {point_3d.z:.1f}) mm")
                
                # Save results
                disparity_path = results_dir / "test_disparity.png"
                # Normalize disparity for visualization
                disparity_vis = cv2.normalize(disparity, None, 0, 255, cv2.NORM_MINMAX, cv2.CV_8U)
                cv2.imwrite(str(disparity_path), disparity_vis)
                logger.info(f"💾 Disparity map saved to {disparity_path}")
                
                logger.info("🎉 Stereo processing test completed successfully!")
            else:
                logger.error(f"❌ Right test image not found: {test_right}")
        else:
            logger.warning("⚠️  No test images found")
    else:
        logger.warning(f"⚠️  Test directory not found: {test_dir}")
    
    logger.info("\n✅ Stereo vision example completed!")


if __name__ == "__main__":
    main()