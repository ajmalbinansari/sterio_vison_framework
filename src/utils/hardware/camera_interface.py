# src/utils/hardware/camera_interface.py

import cv2
import numpy as np
from typing import Tuple, Optional, List, Dict, Any
import threading
import time
import logging
from dataclasses import dataclass
from datetime import datetime

from ...core.data_structures.image_data import StereoImagePair

logger = logging.getLogger(__name__)


@dataclass
class CameraConfig:
    """Camera configuration parameters"""
    width: int = 1280
    height: int = 720
    fps: int = 30
    exposure: Optional[int] = None
    gain: Optional[int] = None
    brightness: Optional[int] = None
    contrast: Optional[int] = None
    saturation: Optional[int] = None


class StereoCamera:
    """Interface for stereo camera setup"""
    
    def __init__(self, 
                 left_camera_id: int = 0,
                 right_camera_id: int = 1,
                 config: Optional[CameraConfig] = None):
        """
        Initialize stereo camera system
        
        Args:
            left_camera_id: ID/index of left camera
            right_camera_id: ID/index of right camera
            config: Camera configuration parameters
        """
        self.left_camera_id = left_camera_id
        self.right_camera_id = right_camera_id
        self.config = config or CameraConfig()
        
        self.left_cap = None
        self.right_cap = None
        self.is_opened = False
        self.capture_thread = None
        self.capture_active = False
        
        # Latest frame storage
        self.latest_left_frame = None
        self.latest_right_frame = None
        self.frame_lock = threading.Lock()
        
        logger.info(f"Initialized stereo camera: L{left_camera_id}, R{right_camera_id}")
    
    def open(self) -> bool:
        """Open camera connections"""
        try:
            # Initialize cameras
            self.left_cap = cv2.VideoCapture(self.left_camera_id)
            self.right_cap = cv2.VideoCapture(self.right_camera_id)
            
            if not (self.left_cap.isOpened() and self.right_cap.isOpened()):
                logger.error("Failed to open one or both cameras")
                return False
            
            # Configure cameras
            self._configure_camera(self.left_cap)
            self._configure_camera(self.right_cap)
            
            self.is_opened = True
            logger.info("Stereo cameras opened successfully")
            return True
            
        except Exception as e:
            logger.error(f"Failed to open cameras: {e}")
            return False
    
    def _configure_camera(self, cap: cv2.VideoCapture):
        """Configure individual camera parameters"""
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.config.width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.config.height)
        cap.set(cv2.CAP_PROP_FPS, self.config.fps)
        
        if self.config.exposure is not None:
            cap.set(cv2.CAP_PROP_EXPOSURE, self.config.exposure)
        if self.config.gain is not None:
            cap.set(cv2.CAP_PROP_GAIN, self.config.gain)
        if self.config.brightness is not None:
            cap.set(cv2.CAP_PROP_BRIGHTNESS, self.config.brightness)
        if self.config.contrast is not None:
            cap.set(cv2.CAP_PROP_CONTRAST, self.config.contrast)
        if self.config.saturation is not None:
            cap.set(cv2.CAP_PROP_SATURATION, self.config.saturation)
    
    def capture_frame_pair(self) -> Optional[StereoImagePair]:
        """Capture a single stereo frame pair"""
        if not self.is_opened:
            logger.error("Cameras not opened")
            return None
        
        try:
            # Capture frames simultaneously
            ret_left, frame_left = self.left_cap.read()
            ret_right, frame_right = self.right_cap.read()
            
            if not (ret_left and ret_right):
                logger.warning("Failed to capture from one or both cameras")
                return None
            
            # Convert BGR to RGB
            frame_left = cv2.cvtColor(frame_left, cv2.COLOR_BGR2RGB)
            frame_right = cv2.cvtColor(frame_right, cv2.COLOR_BGR2RGB)
            
            # Create stereo pair
            return StereoImagePair(
                left_image=frame_left,
                right_image=frame_right,
                timestamp=datetime.now(),
                image_id=f"capture_{int(time.time() * 1000)}",
                metadata={
                    "camera_left_id": self.left_camera_id,
                    "camera_right_id": self.right_camera_id,
                    "resolution": (self.config.width, self.config.height),
                    "fps": self.config.fps
                }
            )
            
        except Exception as e:
            logger.error(f"Frame capture failed: {e}")
            return None
    
    def start_continuous_capture(self):
        """Start continuous frame capture in background thread"""
        if self.capture_active:
            logger.warning("Continuous capture already active")
            return
        
        if not self.is_opened:
            logger.error("Cameras not opened")
            return
        
        self.capture_active = True
        self.capture_thread = threading.Thread(target=self._capture_loop, daemon=True)
        self.capture_thread.start()
        
        logger.info("Started continuous capture")
    
    def _capture_loop(self):
        """Background capture loop"""
        while self.capture_active:
            try:
                frame_pair = self.capture_frame_pair()
                if frame_pair:
                    with self.frame_lock:
                        self.latest_left_frame = frame_pair.left_image
                        self.latest_right_frame = frame_pair.right_image
                
                # Control frame rate
                time.sleep(1.0 / self.config.fps)
                
            except Exception as e:
                logger.error(f"Capture loop error: {e}")
                break
    
    def get_latest_frames(self) -> Optional[StereoImagePair]:
        """Get the latest captured frame pair"""
        with self.frame_lock:
            if self.latest_left_frame is not None and self.latest_right_frame is not None:
                return StereoImagePair(
                    left_image=self.latest_left_frame.copy(),
                    right_image=self.latest_right_frame.copy(),
                    timestamp=datetime.now(),
                    image_id=f"latest_{int(time.time() * 1000)}",
                    metadata={"source": "continuous_capture"}
                )
        return None
    
    def stop_continuous_capture(self):
        """Stop continuous frame capture"""
        if not self.capture_active:
            return
        
        self.capture_active = False
        if self.capture_thread:
            self.capture_thread.join(timeout=2.0)
        
        logger.info("Stopped continuous capture")
    
    def close(self):
        """Close camera connections"""
        self.stop_continuous_capture()
        
        if self.left_cap:
            self.left_cap.release()
        if self.right_cap:
            self.right_cap.release()
        
        self.is_opened = False
        logger.info("Stereo cameras closed")
    
    def get_camera_info(self) -> Dict[str, Any]:
        """Get camera information and current settings"""
        if not self.is_opened:
            return {"error": "Cameras not opened"}
        
        info = {
            "left_camera": {
                "id": self.left_camera_id,
                "width": int(self.left_cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
                "height": int(self.left_cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
                "fps": self.left_cap.get(cv2.CAP_PROP_FPS),
                "exposure": self.left_cap.get(cv2.CAP_PROP_EXPOSURE),
                "gain": self.left_cap.get(cv2.CAP_PROP_GAIN)
            },
            "right_camera": {
                "id": self.right_camera_id,
                "width": int(self.right_cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
                "height": int(self.right_cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
                "fps": self.right_cap.get(cv2.CAP_PROP_FPS),
                "exposure": self.right_cap.get(cv2.CAP_PROP_EXPOSURE),
                "gain": self.right_cap.get(cv2.CAP_PROP_GAIN)
            },
            "config": {
                "target_width": self.config.width,
                "target_height": self.config.height,
                "target_fps": self.config.fps
            }
        }
        
        return info
    
    def __enter__(self):
        """Context manager entry"""
        self.open()
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit"""
        self.close()


# Utility functions for camera discovery
def discover_cameras(max_cameras: int = 10) -> List[int]:
    """
    Discover available cameras on the system
    
    Args:
        max_cameras: Maximum number of cameras to check
        
    Returns:
        List of available camera indices
    """
    available_cameras = []
    
    for i in range(max_cameras):
        cap = cv2.VideoCapture(i)
        if cap.isOpened():
            # Try to read a frame to verify the camera works
            ret, _ = cap.read()
            if ret:
                available_cameras.append(i)
            cap.release()
    
    logger.info(f"Discovered cameras: {available_cameras}")
    return available_cameras


def test_camera_pair(left_id: int, right_id: int) -> bool:
    """
    Test if a camera pair works correctly
    
    Args:
        left_id: Left camera ID
        right_id: Right camera ID
        
    Returns:
        True if both cameras work
    """
    try:
        with StereoCamera(left_id, right_id) as stereo_cam:
            frame_pair = stereo_cam.capture_frame_pair()
            return frame_pair is not None
    except Exception as e:
        logger.error(f"Camera pair test failed: {e}")
        return False


# Example usage and testing
if __name__ == "__main__":
    import matplotlib.pyplot as plt
    
    # Test camera discovery
    cameras = discover_cameras()
    print(f"Available cameras: {cameras}")
    
    if len(cameras) >= 2:
        # Test stereo camera
        left_id, right_id = cameras[0], cameras[1]
        print(f"Testing stereo pair: {left_id}, {right_id}")
        
        with StereoCamera(left_id, right_id) as stereo_cam:
            if stereo_cam.is_opened:
                print("✅ Stereo cameras opened successfully")
                
                # Capture test frame
                frame_pair = stereo_cam.capture_frame_pair()
                if frame_pair:
                    print("✅ Frame capture successful")
                    print(f"Frame shape: {frame_pair.left_image.shape}")
                    
                    # Display frames
                    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 6))
                    ax1.imshow(frame_pair.left_image)
                    ax1.set_title("Left Camera")
                    ax1.axis('off')
                    
                    ax2.imshow(frame_pair.right_image)
                    ax2.set_title("Right Camera")
                    ax2.axis('off')
                    
                    plt.tight_layout()
                    plt.show()
                else:
                    print("❌ Frame capture failed")
            else:
                print("❌ Failed to open stereo cameras")
    else:
        print("❌ Need at least 2 cameras for stereo vision")