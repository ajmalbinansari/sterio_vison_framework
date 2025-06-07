# test_with_your_calibration.py
import cv2
import numpy as np
from src.core.registry.module_registry import get_global_registry
from src.core.data_structures.image_data import StereoImagePair
from datetime import datetime

def setup_your_calibration(processor):
    """Set up your calibration parameters"""
    
    # Your camera matrix
    cam_matrix = np.array([
        [1733.74, 0, 792.27],
        [0, 1733.74, 541.89],
        [0, 0, 1]
    ])
    
    # Set calibration parameters
    processor._camera_matrix_left = cam_matrix
    processor._camera_matrix_right = cam_matrix
    processor._distortion_left = np.zeros(5)
    processor._distortion_right = np.zeros(5)
    processor._rotation_matrix = np.eye(3)
    processor._translation_vector = np.array([536.62, 0, 0])  # Your baseline
    processor._essential_matrix = np.eye(3)
    processor._fundamental_matrix = np.eye(3)
    processor._baseline_distance = 536.62
    processor._reprojection_error = 0.0
    
    # Create Q matrix for 3D reconstruction
    fx, fy = 1733.74, 1733.74
    cx, cy = 792.27, 541.89
    baseline = 536.62
    
    processor._Q_matrix = np.array([
        [1, 0, 0, -cx],
        [0, 1, 0, -cy], 
        [0, 0, 0, fx],
        [0, 0, -1/baseline, 0]
    ])
    
    image_size = (1920, 1080)  # Your image size
    processor._compute_rectification_maps(image_size)
    
    # Mark as calibrated
    processor._is_calibrated = True
    
    print("✅ Your calibration loaded:")
    print(f"   Focal length: fx={fx}, fy={fy}")
    print(f"   Principal point: cx={cx}, cy={cy}")
    print(f"   Baseline: {baseline}")

def test_middlebury_with_your_calibration():
    """Test Middlebury images with your calibration"""
    
    # Create processor with YOUR disparity parameters
    registry = get_global_registry()
    # processor = registry.create_module("SGBM-Processor", {
    #     "algorithm": "SGBM",
    #     "block_size": 15,
    #     "num_disparities": 176,  # Use 176 (next multiple of 16 >= 170)
    #     "min_disparity": 0,      # Start from 0, adjust in post-processing
    #     "uniqueness_ratio": 10,
    #     "speckle_window_size": 50,
    #     "speckle_range": 1
    # })
    
    processor = registry.create_module("BM-Processor", {
    "algorithm": "BM",
    "block_size": 15,
    "num_disparities": 176,
    "min_disparity": 0,
    "uniqueness_ratio": 15,  # BM typically uses higher values
    "speckle_window_size": 100,
    "speckle_range": 2
})
    
    # ADD YOUR CALIBRATION HERE:
    setup_your_calibration(processor)
    
    # Load your Middlebury images (replace with your paths)
    left = cv2.imread("data/stereo_samples/left.png")  # Your left image path
    right = cv2.imread("data/stereo_samples/right.png")  # Your right image path
    
    if left is None or right is None:
        print("❌ Could not load images")
        print("Put your Middlebury images in:")
        print("  data/stereo_samples/left.png")
        print("  data/stereo_samples/right.png")
        return
    
    # Convert to RGB
    left_rgb = cv2.cvtColor(left, cv2.COLOR_BGR2RGB)
    right_rgb = cv2.cvtColor(right, cv2.COLOR_BGR2RGB)
    
    # Create stereo pair
    stereo_pair = StereoImagePair(
        left_image=left_rgb,
        right_image=right_rgb,
        timestamp=datetime.now(),
        image_id="middlebury_test",
        metadata={"dataset": "middlebury"}
    )
    
    print(f"\nProcessing images...")
    print(f"Image size: {left.shape}")
    print(f"Processor calibrated: {processor.is_calibrated}")
    
    try:
        # Since we're calibrated, rectify first
        rectified_pair = processor.rectify_images(stereo_pair)
        print("✅ Images rectified")
        
        # Compute disparity
        disparity = processor.compute_disparity(rectified_pair)
        print("✅ Disparity computed")
        
        # Apply your dataset's disparity range (vmin=55, vmax=142)
        disparity_clipped = np.clip(disparity, 55, 142)
        
        # Show results
        print(f"\nResults:")
        print(f"   Disparity range: {np.min(disparity):.1f} to {np.max(disparity):.1f}")
        print(f"   Your range: 55 to 142")
        print(f"   Valid pixels: {np.sum(disparity > 0)}")
        
        # Visualize
        # Original images
        cv2.imshow('Left Image', left)
        cv2.imshow('Right Image', right)
        
        # Disparity maps
        disparity_vis = cv2.normalize(disparity, None, 0, 255, cv2.NORM_MINMAX, cv2.CV_8U)
        disparity_clipped_vis = cv2.normalize(disparity_clipped, None, 0, 255, cv2.NORM_MINMAX, cv2.CV_8U)
        
        cv2.imshow('Computed Disparity', disparity_vis)
        cv2.imshow('Clipped Disparity (55-142)', disparity_clipped_vis)
        
        # Generate 3D point cloud
        point_cloud = processor.generate_point_cloud(disparity, rectified_pair)
        print(f"   Point cloud: {len(point_cloud)} points")
        
        print(f"\n🎉 SUCCESS! Your calibration works with framework!")
        print("Press any key to close windows...")
        cv2.waitKey(0)
        cv2.destroyAllWindows()
        
    except Exception as e:
        print(f"❌ Processing failed: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    test_middlebury_with_your_calibration()