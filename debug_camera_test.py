#!/usr/bin/env python3
"""
Test script to verify calibration UI works with camera service
Run this to test just the calibration functionality
"""

import tkinter as tk
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.core.services.camera_service import CameraService, CameraAccessMode, CameraConfig
from views.calibration_view import CalibrationView

class TestCalibrationController:
    """Minimal controller for testing calibration UI"""
    
    def __init__(self, root):
        self.root = root
        self.camera_service = CameraService()
        
        # Calibration state
        self.left_camera_id = None
        self.right_camera_id = None
        self.calibration_previewing = False
        
        # Create calibration view
        main_frame = tk.Frame(root)
        main_frame.pack(fill=tk.BOTH, expand=True)
        
        self.calibration_view = CalibrationView(main_frame)
        
        # Register callbacks
        self._register_callbacks()
        
        print("🧪 Test calibration controller initialized")
    
    def _register_callbacks(self):
        """Register test callbacks"""
        callbacks = {
            'detect_cameras': self._handle_detect_cameras,
            'left_camera_changed': self._handle_left_camera_changed,
            'right_camera_changed': self._handle_right_camera_changed,
            'start_preview': self._handle_start_preview,
            'stop_preview': self._handle_stop_preview,
            'get_camera_frames': self._handle_get_camera_frames,
            'capture_image_pair': self._handle_capture_image_pair,
            'test_pattern': self._handle_test_pattern,
        }
        
        for event, callback in callbacks.items():
            self.calibration_view.register_callback(event, callback)
        
        print(f"✅ Registered {len(callbacks)} test callbacks")
    
    def _handle_detect_cameras(self):
        """Test camera detection"""
        print("🔍 TEST: Detecting cameras...")
        cameras = self.camera_service.discover_cameras()
        print(f"📊 TEST: Found cameras: {cameras}")
        return cameras
    
    def _handle_left_camera_changed(self, camera_id):
        """Test left camera change"""
        self.left_camera_id = camera_id
        print(f"🎥 TEST: Left camera set to {camera_id}")
    
    def _handle_right_camera_changed(self, camera_id):
        """Test right camera change"""
        self.right_camera_id = camera_id
        print(f"🎥 TEST: Right camera set to {camera_id}")
    
    def _handle_start_preview(self, left_id, right_id):
        """Test preview start"""
        print(f"🎬 TEST: Starting preview - Left: {left_id}, Right: {right_id}")
        
        try:
            self.left_camera_id = left_id
            self.right_camera_id = right_id
            
            # Request camera access
            success = self.camera_service.request_camera_access(
                consumer_id="test_calibration",
                cameras_needed=[left_id, right_id],
                access_mode=CameraAccessMode.SHARED,
                config=CameraConfig(width=640, height=480, fps=30)
            )
            
            if success:
                streaming_success = self.camera_service.start_streaming()
                if streaming_success:
                    self.calibration_previewing = True
                    print("✅ TEST: Preview started successfully")
                    return True
                else:
                    print("❌ TEST: Streaming failed")
                    return False
            else:
                print("❌ TEST: Camera access failed")
                return False
                
        except Exception as e:
            print(f"❌ TEST: Preview error: {e}")
            return False
    
    def _handle_stop_preview(self):
        """Test preview stop"""
        print("⏹️ TEST: Stopping preview")
        self.calibration_previewing = False
        self.camera_service.release_camera_access("test_calibration")
    
    def _handle_get_camera_frames(self):
        """Test frame capture"""
        if not self.calibration_previewing or self.left_camera_id is None or self.right_camera_id is None:
            return None
        
        try:
            # Try streaming frames first
            left_frame = self.camera_service.get_latest_frame(self.left_camera_id)
            right_frame = self.camera_service.get_latest_frame(self.right_camera_id)
            
            if left_frame is not None and right_frame is not None:
                return (left_frame, right_frame)
            
            # Fallback to direct capture
            left_frame = self.camera_service.capture_frame(self.left_camera_id)
            right_frame = self.camera_service.capture_frame(self.right_camera_id)
            
            if left_frame is not None and right_frame is not None:
                return (left_frame, right_frame)
            
        except Exception as e:
            print(f"❌ TEST: Frame capture error: {e}")
        
        return None
    
    def _handle_capture_image_pair(self):
        """Test image capture"""
        print("📸 TEST: Capturing image pair")
        return True  # Fake success for UI testing
    
    def _handle_test_pattern(self):
        """Test pattern detection"""
        print("🔍 TEST: Testing pattern detection")
        return {
            'left_detected': True,
            'right_detected': True,
            'left_corners_count': 40,
            'right_corners_count': 40,
            'both_detected': True,
            'pattern_points': 40
        }  # Fake success for UI testing
    
    def cleanup(self):
        """Cleanup test controller"""
        self.camera_service.cleanup()

def main():
    """Run calibration UI test"""
    print("🧪 Calibration UI Test")
    print("=" * 50)
    
    root = tk.Tk()
    root.title("Calibration UI Test")
    root.geometry("1000x700")
    
    # Create test controller
    controller = TestCalibrationController(root)
    
    # Cleanup on close
    def on_closing():
        controller.cleanup()
        root.destroy()
    
    root.protocol("WM_DELETE_WINDOW", on_closing)
    
    print("🚀 Starting UI test...")
    print("\nTest Steps:")
    print("1. Click 'Detect Cameras'")
    print("2. Select different cameras for left/right")
    print("3. Click 'Start Preview'")
    print("4. You should see camera feeds!")
    print("5. Test other buttons")
    
    root.mainloop()

if __name__ == "__main__":
    main()