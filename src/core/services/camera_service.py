# src/core/services/camera_service.py (FIXED FOR MACOS)
"""
Centralized Camera Service for the Framework
Manages all camera access, coordinates between plugins, prevents conflicts
FIXED: Better macOS support with AVFoundation backend and permissions handling
"""

import cv2
import numpy as np
import threading
import time
import logging
import platform
from typing import Dict, List, Optional, Callable, Tuple, Any
from dataclasses import dataclass
from datetime import datetime
from enum import Enum
from pathlib import Path

from src.core.data_structures.image_data import StereoImagePair
from src.core.exceptions.base_exceptions import StereoFrameworkError


class CameraAccessMode(Enum):
    """Camera access modes"""
    SHARED = "shared"           # Multiple consumers can receive frames
    EXCLUSIVE = "exclusive"     # Only one consumer gets access
    CALIBRATION = "calibration" # Special mode for calibration workflow


class CameraServiceError(StereoFrameworkError):
    """Camera service specific errors"""
    pass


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
    auto_exposure: bool = True
    auto_white_balance: bool = True


@dataclass
class CameraAccessRequest:
    """Camera access request details"""
    consumer_id: str
    access_mode: CameraAccessMode
    cameras_needed: List[int]  # Camera IDs needed
    callback: Optional[Callable] = None
    config: Optional[CameraConfig] = None
    priority: int = 0  # Higher number = higher priority


class CameraService:
    """
    Centralized camera service for the framework
    FIXED: Enhanced macOS support with proper backend selection
    """
    
    def __init__(self):
        self.logger = logging.getLogger(self.__class__.__name__)
        
        # Platform detection
        self.is_macos = platform.system() == "Darwin"
        self.is_windows = platform.system() == "Windows"
        self.is_linux = platform.system() == "Linux"
        
        # Select appropriate backend
        if self.is_macos:
            self.camera_backend = cv2.CAP_AVFOUNDATION
            self.logger.info("🍎 macOS detected - Using AVFoundation backend")
        elif self.is_windows:
            self.camera_backend = cv2.CAP_DSHOW
            self.logger.info("🪟 Windows detected - Using DirectShow backend")
        else:
            self.camera_backend = cv2.CAP_V4L2
            self.logger.info("🐧 Linux detected - Using V4L2 backend")
        
        # Camera state
        self.available_cameras: List[int] = []
        self.active_cameras: Dict[int, cv2.VideoCapture] = {}
        self.camera_configs: Dict[int, CameraConfig] = {}
        
        # Access management
        self.access_requests: List[CameraAccessRequest] = []
        self.active_consumers: Dict[str, CameraAccessRequest] = {}
        self.exclusive_owner: Optional[str] = None
        
        # Streaming state
        self.streaming_active: bool = False
        self.stream_thread: Optional[threading.Thread] = None
        self.frame_callbacks: Dict[str, Callable] = {}
        self.latest_frames: Dict[int, np.ndarray] = {}
        self.latest_stereo_pair: Optional[StereoImagePair] = None
        
        # Thread safety
        self.lock = threading.RLock()
        self.stop_streaming = threading.Event()
        
        # Performance tracking
        self.frame_counts: Dict[int, int] = {}
        self.last_fps_check: float = time.time()
        
        self.logger.info("🎥 Camera Service initialized")
        
        # Auto-discover cameras on startup
        self.discover_cameras()
    
    def discover_cameras(self, max_cameras: int = 4) -> List[int]:
        """
        Discover available cameras with better macOS support
        FIXED: Reduced max_cameras and better error handling
        """
        self.logger.info(f"🔍 Discovering cameras on {platform.system()} (checking {max_cameras} indices)...")
        
        discovered = []
        
        for i in range(max_cameras):
            try:
                self.logger.debug(f"Testing camera {i}...")
                
                # Create VideoCapture with specific backend
                cap = cv2.VideoCapture(i, self.camera_backend)
                
                if cap.isOpened():
                    self.logger.debug(f"Camera {i} opened successfully")
                    
                    # Try to read a frame to verify the camera works
                    ret, frame = cap.read()
                    if ret and frame is not None:
                        height, width = frame.shape[:2]
                        discovered.append(i)
                        self.logger.info(f"✅ Camera {i} discovered: {width}x{height}")
                    else:
                        self.logger.debug(f"❌ Camera {i} opened but no frame (may need permissions)")
                else:
                    self.logger.debug(f"❌ Camera {i} failed to open")
                
                cap.release()
                
            except Exception as e:
                self.logger.debug(f"❌ Camera {i} error: {e}")
                continue
        
        with self.lock:
            self.available_cameras = discovered
        
        if not discovered:
            self.logger.warning("⚠️ No cameras found! This might be due to:")
            if self.is_macos:
                self.logger.warning("   - Camera permissions not granted to Python/Terminal")
                self.logger.warning("   - Go to System Preferences > Security & Privacy > Camera")
                self.logger.warning("   - Enable camera access for Terminal or your IDE")
            self.logger.warning("   - Cameras in use by another application")
            self.logger.warning("   - No cameras connected to the system")
        else:
            self.logger.info(f"🎥 Camera discovery complete: {len(discovered)} cameras found: {discovered}")
        
        return discovered
    
    def get_available_cameras(self) -> List[Dict[str, Any]]:
        """Get list of available cameras with their info"""
        camera_info = []
        
        for camera_id in self.available_cameras:
            try:
                # Get camera properties temporarily with proper backend
                cap = cv2.VideoCapture(camera_id, self.camera_backend)
                if cap.isOpened():
                    info = {
                        'id': camera_id,
                        'name': f"Camera {camera_id}",
                        'resolution': (
                            int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
                            int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                        ),
                        'fps': cap.get(cv2.CAP_PROP_FPS),
                        'in_use': camera_id in self.active_cameras,
                        'exclusive_owner': self.exclusive_owner if camera_id in self.active_cameras else None
                    }
                    camera_info.append(info)
                cap.release()
            except Exception as e:
                self.logger.warning(f"Error getting info for camera {camera_id}: {e}")
        
        return camera_info
    
    def request_camera_access(self, 
                            consumer_id: str,
                            cameras_needed: List[int],
                            access_mode: CameraAccessMode = CameraAccessMode.SHARED,
                            config: Optional[CameraConfig] = None,
                            callback: Optional[Callable] = None,
                            priority: int = 0) -> bool:
        """Request access to cameras with better error handling"""
        self.logger.info(f"📝 Camera access request from {consumer_id}: {cameras_needed} ({access_mode.value})")
        print(f"🔧 CAMERA SERVICE CALL: consumer_id={repr(consumer_id)}, cameras_needed={repr(cameras_needed)}")
        with self.lock:
            # Validate cameras exist
            for camera_id in cameras_needed:
                if camera_id not in self.available_cameras:
                    self.logger.error(f"❌ Camera {camera_id} not available. Available: {self.available_cameras}")
                    return False
            
            # Check for conflicts
            if access_mode == CameraAccessMode.EXCLUSIVE:
                # Check if any requested camera is in use
                for camera_id in cameras_needed:
                    if camera_id in self.active_cameras:
                        current_owner = self._get_camera_owner(camera_id)
                        self.logger.warning(f"❌ Camera {camera_id} already in use by {current_owner}")
                        return False
                
                # Grant exclusive access
                self._grant_exclusive_access(consumer_id, cameras_needed, config)
                
            elif access_mode == CameraAccessMode.CALIBRATION:
                # Calibration mode - kick out other users if necessary
                self._handle_calibration_access(consumer_id, cameras_needed, config)
                
            else:  # SHARED mode
                # Add to shared access
                self._grant_shared_access(consumer_id, cameras_needed, config, callback)
            
            # Create access request record
            request = CameraAccessRequest(
                consumer_id=consumer_id,
                access_mode=access_mode,
                cameras_needed=cameras_needed,
                callback=callback,
                config=config,
                priority=priority
            )
            
            self.access_requests.append(request)
            self.active_consumers[consumer_id] = request
            
            self.logger.info(f"✅ Camera access granted to {consumer_id}")
            return True
    
    def release_camera_access(self, consumer_id: str) -> bool:
        """Release camera access for a consumer"""
        self.logger.info(f"🔓 Releasing camera access for {consumer_id}")
        
        with self.lock:
            if consumer_id not in self.active_consumers:
                self.logger.warning(f"❌ {consumer_id} does not have active camera access")
                return False
            
            request = self.active_consumers[consumer_id]
            
            # Remove from callbacks if shared mode
            if consumer_id in self.frame_callbacks:
                del self.frame_callbacks[consumer_id]
            
            # If exclusive owner, release cameras
            if self.exclusive_owner == consumer_id:
                self._release_exclusive_access()
            
            # Remove from active consumers
            del self.active_consumers[consumer_id]
            
            # Remove from requests list
            self.access_requests = [r for r in self.access_requests if r.consumer_id != consumer_id]
            
            self.logger.info(f"✅ Camera access released for {consumer_id}")
            return True
    
    def start_streaming(self) -> bool:
        """Start camera streaming service"""
        if self.streaming_active:
            self.logger.warning("Camera streaming already active")
            return True
        
        self.logger.info("🎬 Starting camera streaming service...")
        
        with self.lock:
            if not self.active_cameras:
                self.logger.warning("No active cameras to stream from")
                return False
            
            self.streaming_active = True
            self.stop_streaming.clear()
            
            # Start streaming thread
            self.stream_thread = threading.Thread(target=self._streaming_loop, daemon=True)
            self.stream_thread.start()
            
            self.logger.info("✅ Camera streaming started")
            return True
    
    def stop_streaming_service(self) -> None:
        """Stop camera streaming service"""
        if not self.streaming_active:
            return
        
        self.logger.info("⏹️ Stopping camera streaming service...")
        
        self.stop_streaming.set()
        self.streaming_active = False
        
        if self.stream_thread and self.stream_thread.is_alive():
            self.stream_thread.join(timeout=2.0)
        
        self.logger.info("✅ Camera streaming stopped")
    
    def get_latest_frame(self, camera_id: int) -> Optional[np.ndarray]:
        """Get the latest frame from a specific camera"""
        with self.lock:
            return self.latest_frames.get(camera_id, None)
    
    def get_latest_stereo_pair(self) -> Optional[StereoImagePair]:
        """Get the latest stereo image pair"""
        with self.lock:
            return self.latest_stereo_pair
    
    def capture_frame(self, camera_id: int) -> Optional[np.ndarray]:
        """Capture a single frame from a camera with better error handling"""
        with self.lock:
            if camera_id not in self.active_cameras:
                self.logger.error(f"Camera {camera_id} not active")
                return None
            
            try:
                cap = self.active_cameras[camera_id]
                ret, frame = cap.read()
                
                if ret and frame is not None:
                    # Convert BGR to RGB for consistency
                    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    return frame_rgb
                else:
                    self.logger.warning(f"Failed to capture frame from camera {camera_id}")
                    return None
                    
            except Exception as e:
                self.logger.error(f"Error capturing frame from camera {camera_id}: {e}")
                return None
    
    def capture_stereo_pair(self, left_camera_id: int, right_camera_id: int) -> Optional[StereoImagePair]:
        """Capture a synchronized stereo image pair"""
        with self.lock:
            if left_camera_id not in self.active_cameras or right_camera_id not in self.active_cameras:
                self.logger.error(f"Stereo cameras {left_camera_id}, {right_camera_id} not both active")
                return None
            
            try:
                # Capture frames as simultaneously as possible
                left_frame = self.capture_frame(left_camera_id)
                right_frame = self.capture_frame(right_camera_id)
                
                if left_frame is not None and right_frame is not None:
                    return StereoImagePair(
                        left_image=left_frame,
                        right_image=right_frame,
                        timestamp=datetime.now(),
                        image_id=f"stereo_{int(time.time() * 1000)}",
                        metadata={
                            "left_camera_id": left_camera_id,
                            "right_camera_id": right_camera_id,
                            "service": "camera_service"
                        }
                    )
                else:
                    self.logger.warning("Failed to capture stereo pair")
                    return None
                    
            except Exception as e:
                self.logger.error(f"Error capturing stereo pair: {e}")
                return None
    
    def configure_camera(self, camera_id: int, config: CameraConfig) -> bool:
        """Configure a camera's settings"""
        with self.lock:
            if camera_id not in self.active_cameras:
                self.logger.error(f"Camera {camera_id} not active")
                return False
            
            try:
                cap = self.active_cameras[camera_id]
                
                # Apply configuration with better error handling
                success = True
                
                if not cap.set(cv2.CAP_PROP_FRAME_WIDTH, config.width):
                    self.logger.warning(f"Failed to set width {config.width} for camera {camera_id}")
                    success = False
                    
                if not cap.set(cv2.CAP_PROP_FRAME_HEIGHT, config.height):
                    self.logger.warning(f"Failed to set height {config.height} for camera {camera_id}")
                    success = False
                    
                if not cap.set(cv2.CAP_PROP_FPS, config.fps):
                    self.logger.warning(f"Failed to set FPS {config.fps} for camera {camera_id}")
                    success = False
                
                # Optional parameters
                if config.exposure is not None:
                    cap.set(cv2.CAP_PROP_EXPOSURE, config.exposure)
                if config.gain is not None:
                    cap.set(cv2.CAP_PROP_GAIN, config.gain)
                if config.brightness is not None:
                    cap.set(cv2.CAP_PROP_BRIGHTNESS, config.brightness)
                if config.contrast is not None:
                    cap.set(cv2.CAP_PROP_CONTRAST, config.contrast)
                if config.saturation is not None:
                    cap.set(cv2.CAP_PROP_SATURATION, config.saturation)
                
                # Store configuration
                self.camera_configs[camera_id] = config
                
                # Verify actual settings
                actual_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                actual_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                actual_fps = cap.get(cv2.CAP_PROP_FPS)
                
                self.logger.info(f"✅ Camera {camera_id} configured: {actual_width}x{actual_height}@{actual_fps:.1f}fps")
                return success
                
            except Exception as e:
                self.logger.error(f"Error configuring camera {camera_id}: {e}")
                return False
    
    def get_camera_status(self) -> Dict[str, Any]:
        """Get comprehensive camera service status"""
        with self.lock:
            return {
                'available_cameras': len(self.available_cameras),
                'active_cameras': len(self.active_cameras),
                'streaming_active': self.streaming_active,
                'exclusive_owner': self.exclusive_owner,
                'active_consumers': list(self.active_consumers.keys()),
                'camera_details': self.get_available_cameras(),
                'frame_rates': self._calculate_frame_rates(),
                'platform': platform.system(),
                'backend': self.camera_backend
            }
    
    # Private methods (keeping most of the original implementation)
    
    def _grant_exclusive_access(self, consumer_id: str, cameras_needed: List[int], config: Optional[CameraConfig]):
        """Grant exclusive access to cameras"""
        # Close any existing cameras first
        self._close_all_cameras()
        
        # Open requested cameras
        for camera_id in cameras_needed:
            self._open_camera(camera_id, config)
        
        self.exclusive_owner = consumer_id
        self.logger.info(f"🔒 Exclusive access granted to {consumer_id} for cameras {cameras_needed}")
    
    def _grant_shared_access(self, consumer_id: str, cameras_needed: List[int], 
                           config: Optional[CameraConfig], callback: Optional[Callable]):
        """Grant shared access to cameras"""
        # Open cameras if not already open
        for camera_id in cameras_needed:
            if camera_id not in self.active_cameras:
                self._open_camera(camera_id, config)
        
        # Add callback for frame delivery
        if callback:
            self.frame_callbacks[consumer_id] = callback
        
        # Start streaming if not already active
        if not self.streaming_active:
            self.start_streaming()
    
    def _handle_calibration_access(self, consumer_id: str, cameras_needed: List[int], config: Optional[CameraConfig]):
        """Handle calibration access - can override other users"""
        self.logger.info(f"🎯 Handling calibration access for {consumer_id}")
        
        # Stop streaming to other consumers
        if self.streaming_active:
            self.stop_streaming_service()
        
        # Notify other consumers they're being suspended
        for other_consumer in list(self.active_consumers.keys()):
            if other_consumer != consumer_id:
                self.logger.info(f"⏸️ Suspending {other_consumer} for calibration")
        
        # Grant exclusive access for calibration
        self._grant_exclusive_access(consumer_id, cameras_needed, config)
    
    def _release_exclusive_access(self):
        """Release exclusive access and restore shared access if needed"""
        self.exclusive_owner = None
        self._close_all_cameras()
        
        # Restore shared access for remaining consumers
        shared_consumers = [req for req in self.access_requests 
                          if req.access_mode == CameraAccessMode.SHARED]
        
        if shared_consumers:
            self.logger.info("🔄 Restoring shared camera access")
            for request in shared_consumers:
                self._grant_shared_access(request.consumer_id, request.cameras_needed, 
                                        request.config, request.callback)
    
    def _open_camera(self, camera_id: int, config: Optional[CameraConfig] = None):
        """Open a specific camera with proper backend"""
        try:
            # Use the platform-specific backend
            cap = cv2.VideoCapture(camera_id, self.camera_backend)
            
            if not cap.isOpened():
                raise CameraServiceError(f"Failed to open camera {camera_id} with backend {self.camera_backend}")
            
            # Configure camera if config provided
            if config:
                self.configure_camera(camera_id, config)
            
            self.active_cameras[camera_id] = cap
            self.frame_counts[camera_id] = 0
            
            self.logger.info(f"📹 Camera {camera_id} opened with backend {self.camera_backend}")
            
        except Exception as e:
            self.logger.error(f"Failed to open camera {camera_id}: {e}")
            raise CameraServiceError(f"Failed to open camera {camera_id}: {e}")
    
    def _close_camera(self, camera_id: int):
        """Close a specific camera"""
        if camera_id in self.active_cameras:
            try:
                self.active_cameras[camera_id].release()
                del self.active_cameras[camera_id]
                if camera_id in self.frame_counts:
                    del self.frame_counts[camera_id]
                if camera_id in self.latest_frames:
                    del self.latest_frames[camera_id]
                
                self.logger.debug(f"📴 Camera {camera_id} closed")
            except Exception as e:
                self.logger.error(f"Error closing camera {camera_id}: {e}")
    
    def _close_all_cameras(self):
        """Close all active cameras"""
        for camera_id in list(self.active_cameras.keys()):
            self._close_camera(camera_id)
    
    def _get_camera_owner(self, camera_id: int) -> Optional[str]:
        """Get the owner of a specific camera"""
        if self.exclusive_owner:
            return self.exclusive_owner
        
        # For shared mode, return list of consumers
        consumers = [req.consumer_id for req in self.access_requests 
                    if camera_id in req.cameras_needed]
        return f"shared:{','.join(consumers)}" if consumers else None
    
    def _streaming_loop(self):
        """Main streaming loop that runs in background thread"""
        self.logger.debug("🎬 Streaming loop started")
        
        while not self.stop_streaming.is_set() and self.streaming_active:
            try:
                current_time = time.time()
                
                # Capture frames from all active cameras
                with self.lock:
                    for camera_id, cap in self.active_cameras.items():
                        try:
                            ret, frame = cap.read()
                            if ret and frame is not None:
                                # Convert BGR to RGB
                                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                                self.latest_frames[camera_id] = frame_rgb
                                self.frame_counts[camera_id] += 1
                        except Exception as e:
                            self.logger.warning(f"Error capturing from camera {camera_id}: {e}")
                    
                    # Create stereo pair if we have left/right cameras
                    if len(self.active_cameras) >= 2:
                        camera_ids = sorted(self.active_cameras.keys())
                        left_id, right_id = camera_ids[0], camera_ids[1]
                        
                        if left_id in self.latest_frames and right_id in self.latest_frames:
                            self.latest_stereo_pair = StereoImagePair(
                                left_image=self.latest_frames[left_id],
                                right_image=self.latest_frames[right_id],
                                timestamp=datetime.now(),
                                image_id=f"stream_{int(current_time * 1000)}",
                                metadata={"source": "camera_service_stream"}
                            )
                    
                    # Deliver frames to callbacks
                    for consumer_id, callback in self.frame_callbacks.items():
                        try:
                            if len(self.latest_frames) == 1:
                                # Single camera
                                frame = next(iter(self.latest_frames.values()))
                                callback(frame)
                            elif self.latest_stereo_pair:
                                # Stereo pair
                                callback(self.latest_stereo_pair)
                        except Exception as e:
                            self.logger.warning(f"Error in callback for {consumer_id}: {e}")
                
                # Control frame rate (aim for ~30 FPS)
                time.sleep(1.0 / 30.0)
                
            except Exception as e:
                self.logger.error(f"Error in streaming loop: {e}")
                time.sleep(0.1)  # Brief pause on error
        
        self.logger.debug("🏁 Streaming loop ended")
    
    def _calculate_frame_rates(self) -> Dict[int, float]:
        """Calculate current frame rates for active cameras"""
        current_time = time.time()
        time_elapsed = current_time - self.last_fps_check
        
        if time_elapsed < 1.0:  # Only calculate every second
            return {}
        
        fps_data = {}
        for camera_id, frame_count in self.frame_counts.items():
            fps = frame_count / time_elapsed
            fps_data[camera_id] = round(fps, 1)
        
        # Reset counters
        self.frame_counts = {cid: 0 for cid in self.frame_counts}
        self.last_fps_check = current_time
        
        return fps_data
    
    def cleanup(self):
        """Cleanup camera service resources"""
        self.logger.info("🧹 Cleaning up camera service...")
        
        self.stop_streaming_service()
        self._close_all_cameras()
        
        with self.lock:
            self.active_consumers.clear()
            self.access_requests.clear()
            self.frame_callbacks.clear()
            self.latest_frames.clear()
            self.exclusive_owner = None
        
        self.logger.info("✅ Camera service cleanup complete")
    
    def __del__(self):
        """Destructor - cleanup on deletion"""
        try:
            self.cleanup()
        except:
            pass  # Ignore errors during destruction