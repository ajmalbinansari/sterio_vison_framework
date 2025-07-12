"""
Dedicated Camera Controller
"""
from typing import List, Dict, Any, Optional
from .base_controller import BaseController
from src.core.services.camera_service import CameraService, CameraAccessMode, CameraConfig

class CameraController(BaseController):
    """Handles all camera-related operations"""
    
    def __init__(self, camera_service: CameraService, main_controller=None):
        super().__init__(main_controller)
        self.camera_service = camera_service
        
    def initialize(self) -> bool:
        """Initialize camera controller"""
        try:
            self.camera_service.discover_cameras()
            return True
        except Exception as e:
            print(f"❌ Camera controller initialization failed: {e}")
            return False
    
    def cleanup(self) -> None:
        """Cleanup camera resources"""
        self.camera_service.cleanup()
    
    def discover_cameras(self) -> List[int]:
        """Discover available cameras"""
        return self.camera_service.discover_cameras()
    
    def get_camera_status(self) -> Dict[str, Any]:
        """Get camera service status"""
        return self.camera_service.get_camera_status()
    
    def request_camera_access(self, consumer_id: str, cameras_needed: List[int], 
                            access_mode: CameraAccessMode = CameraAccessMode.SHARED,
                            config: Optional[CameraConfig] = None) -> bool:
        """Request camera access"""
        return self.camera_service.request_camera_access(
            consumer_id, cameras_needed, access_mode, config
        )
    
    def release_camera_access(self, consumer_id: str) -> bool:
        """Release camera access"""
        return self.camera_service.release_camera_access(consumer_id)
    
    def start_streaming(self) -> bool:
        """Start camera streaming"""
        return self.camera_service.start_streaming()
    
    def stop_streaming(self) -> None:
        """Stop camera streaming"""
        self.camera_service.stop_streaming_service()
    
    def capture_frame(self, camera_id: int):
        """Capture single frame"""
        return self.camera_service.capture_frame(camera_id)
    
    def capture_stereo_pair(self, left_camera_id: int, right_camera_id: int):
        """Capture stereo pair"""
        return self.camera_service.capture_stereo_pair(left_camera_id, right_camera_id)
    
    def get_latest_frame(self, camera_id: int):
        """Get latest frame from streaming"""
        return self.camera_service.get_latest_frame(camera_id)