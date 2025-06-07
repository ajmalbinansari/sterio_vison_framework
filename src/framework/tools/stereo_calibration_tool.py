"""
Stereo Calibration Tool
Standalone tool for stereo camera calibration using the framework
"""

import argparse
import cv2
import numpy as np
from pathlib import Path
import logging
from datetime import datetime

from ...modules.stereo_vision import SGBMStereoProcessor
from ...core.data_structures.image_data import StereoImagePair


class StereoCalibrationTool:
    """Tool for stereo camera calibration with live preview"""
    
    def __init__(self, config: dict):
        self.config = config
        self.processor = SGBMStereoProcessor(config)
        self.logger = logging.getLogger(self.__class__.__name__)
        
    def capture_calibration_images(self, 
                                 camera_left: int = 0, 
                                 camera_right: int = 1,
                                 output_dir: Path = Path("calibration_images"),
                                 num_images: int = 20):
        """Capture calibration images from live cameras"""
        
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # Initialize cameras
        cap_left = cv2.VideoCapture(camera_left)
        cap_right = cv2.VideoCapture(camera_right)
        
        if not (cap_left.isOpened() and cap_right.isOpened()):
            raise RuntimeError("Could not open cameras")
        
        # Set camera properties
        for cap in [cap_left, cap_right]:
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
            cap.set(cv2.CAP_PROP_FPS, 30)
        
        captured = 0
        chessboard_size = (9, 6)
        
        print(f"Starting calibration image capture...")
        print(f"Target: {num_images} images")
        print(f"Press SPACE to capture, ESC to exit")
        
        while captured < num_images:
            ret_left, frame_left = cap_left.read()
            ret_right, frame_right = cap_right.read()
            
            if not (ret_left and ret_right):
                continue
            
            # Convert to grayscale for corner detection
            gray_left = cv2.cvtColor(frame_left, cv2.COLOR_BGR2GRAY)
            gray_right = cv2.cvtColor(frame_right, cv2.COLOR_BGR2GRAY)
            
            # Find chessboard corners
            ret_left, corners_left = cv2.findChessboardCorners(gray_left, chessboard_size)
            ret_right, corners_right = cv2.findChessboardCorners(gray_right, chessboard_size)
            
            # Draw corners if found
            if ret_left:
                cv2.drawChessboardCorners(frame_left, chessboard_size, corners_left, ret_left)
            if ret_right:
                cv2.drawChessboardCorners(frame_right, chessboard_size, corners_right, ret_right)
            
            # Create combined view
            combined = np.hstack([frame_left, frame_right])
            
            # Add status text
            status = f"Captured: {captured}/{num_images}"
            cv2.putText(combined, status, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            
            if ret_left and ret_right:
                cv2.putText(combined, "READY - Press SPACE", (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            else:
                cv2.putText(combined, "Position chessboard", (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
            
            cv2.imshow('Stereo Calibration', combined)
            
            key = cv2.waitKey(1) & 0xFF
            
            if key == 27:  # ESC
                break
            elif key == 32 and ret_left and ret_right:  # SPACE
                # Save images
                left_path = output_dir / f"left_{captured:02d}.jpg"
                right_path = output_dir / f"right_{captured:02d}.jpg"
                
                cv2.imwrite(str(left_path), frame_left)
                cv2.imwrite(str(right_path), frame_right)
                
                captured += 1
                print(f"Captured image pair {captured}")
        
        cap_left.release()
        cap_right.release()
        cv2.destroyAllWindows()
        
        print(f"Calibration capture complete: {captured} image pairs saved")
        return captured
    
    def run_calibration_from_directory(self, 
                                     calibration_dir: Path,
                                     output_file: Path):
        """Run calibration from captured images"""
        
        # Load calibration images (reuse the function from the example above)
        from examples.basic_framework_usage.stereo_vision_only import load_calibration_images
        
        calibration_images = load_calibration_images(calibration_dir)
        
        if len(calibration_images) < 10:
            raise ValueError(f"Need at least 10 calibration images, found {len(calibration_images)}")
        
        print(f"Running calibration with {len(calibration_images)} image pairs...")
        
        success = self.processor.calibrate_cameras(
            calibration_images=calibration_images,
            chessboard_size=(9, 6),
            square_size=25.0
        )
        
        if success:
            # Save calibration
            self.processor.save_calibration(str(output_file))
            
            # Print results
            metrics = self.processor.get_calibration_quality_metrics()
            print("\n=== Calibration Results ===")
            print(f"Reprojection Error: {metrics['reprojection_error']:.4f} pixels")
            print(f"Calibration Score: {metrics['calibration_score']:.3f}")
            print(f"Baseline Distance: {self.processor.baseline_distance:.2f} mm")
            print(f"Calibration saved to: {output_file}")
            
            return True
        else:
            print("❌ Calibration failed!")
            return False


def main():
    """Command line interface for calibration tool"""
    parser = argparse.ArgumentParser(description="Stereo Camera Calibration Tool")
    parser.add_argument("--mode", choices=["capture", "calibrate"], required=True,
                       help="Mode: capture images or run calibration")
    parser.add_argument("--camera-left", type=int, default=0,
                       help="Left camera index")
    parser.add_argument("--camera-right", type=int, default=1,
                       help="Right camera index")
    parser.add_argument("--output-dir", type=Path, default=Path("calibration_images"),
                       help="Output directory for images")
    parser.add_argument("--calibration-file", type=Path, default=Path("stereo_calibration.yaml"),
                       help="Calibration output file")
    parser.add_argument("--num-images", type=int, default=20,
                       help="Number of calibration images to capture")
    
    args = parser.parse_args()
    
    # Default SGBM configuration
    config = {
        "algorithm": "SGBM",
        "block_size": 15,
        "num_disparities": 96,
        "min_disparity": 0,
        "uniqueness_ratio": 10
    }
    
    tool = StereoCalibrationTool(config)
    
    if args.mode == "capture":
        tool.capture_calibration_images(
            camera_left=args.camera_left,
            camera_right=args.camera_right,
            output_dir=args.output_dir,
            num_images=args.num_images
        )
    elif args.mode == "calibrate":
        tool.run_calibration_from_directory(
            calibration_dir=args.output_dir,
            output_file=args.calibration_file
        )


if __name__ == "__main__":
    main()