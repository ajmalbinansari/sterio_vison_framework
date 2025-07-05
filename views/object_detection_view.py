# views/object_detection_view.py
"""
Object Detection View for live camera feed with detection overlay
"""
import tkinter as tk
from tkinter import ttk
import cv2
import numpy as np
from PIL import Image, ImageTk
import threading
import time
from typing import Callable, Optional, Dict, Any, List

class ObjectDetectionView:
    """View for real-time object detection with camera feed"""
    
    def __init__(self, parent_frame: ttk.Frame):
        self.parent_frame = parent_frame
        self.callbacks: Dict[str, Callable] = {}
        
        # Camera and detection state
        self.camera = None
        self.is_detecting = False
        self.detection_thread = None
        self.current_frame = None
        
        # UI components
        self.video_label: Optional[tk.Label] = None
        self.confidence_var = tk.DoubleVar(value=0.5)
        self.max_objects_var = tk.IntVar(value=10)
        self.plugin_var = tk.StringVar()
        self.camera_var = tk.StringVar()
        
        self.setup_detection_ui()
    
    def register_callback(self, event: str, callback: Callable) -> None:
        """Register callback for detection events"""
        self.callbacks[event] = callback
    
    def setup_detection_ui(self) -> None:
        """Setup the object detection interface"""
        main_frame = ttk.Frame(self.parent_frame, padding="10")
        main_frame.pack(fill=tk.BOTH, expand=True)
        
        # Controls panel
        self._create_controls_panel(main_frame)
        
        # Video feed
        self._create_video_panel(main_frame)
        
        # Detection results
        self._create_results_panel(main_frame)
    
    def _create_controls_panel(self, parent: ttk.Frame) -> None:
        """Create detection controls"""
        controls_frame = ttk.LabelFrame(parent, text="Detection Controls", padding="10")
        controls_frame.pack(fill=tk.X, pady=(0, 10))
        
        # Row 1: Plugin and Camera selection
        row1 = ttk.Frame(controls_frame)
        row1.pack(fill=tk.X, pady=(0, 10))
        
        ttk.Label(row1, text="Detection Plugin:").pack(side=tk.LEFT)
        self.plugin_combo = ttk.Combobox(row1, textvariable=self.plugin_var, width=20, state="readonly")
        self.plugin_combo.pack(side=tk.LEFT, padx=(5, 15))
        
        ttk.Label(row1, text="Camera:").pack(side=tk.LEFT)
        self.camera_combo = ttk.Combobox(row1, textvariable=self.camera_var, width=15, state="readonly")
        self.camera_combo.pack(side=tk.LEFT, padx=(5, 0))
        
        # Row 2: Settings
        row2 = ttk.Frame(controls_frame)
        row2.pack(fill=tk.X, pady=(0, 10))
        
        ttk.Label(row2, text="Confidence:").pack(side=tk.LEFT)
        confidence_scale = ttk.Scale(row2, from_=0.1, to=1.0, variable=self.confidence_var, 
                                   orient=tk.HORIZONTAL, length=150)
        confidence_scale.pack(side=tk.LEFT, padx=(5, 5))
        self.confidence_label = ttk.Label(row2, text="0.5")
        self.confidence_label.pack(side=tk.LEFT, padx=(0, 15))
        
        ttk.Label(row2, text="Max Objects:").pack(side=tk.LEFT)
        max_objects_spinbox = ttk.Spinbox(row2, from_=1, to=50, textvariable=self.max_objects_var, width=5)
        max_objects_spinbox.pack(side=tk.LEFT, padx=(5, 0))
        
        # Row 3: Control buttons
        row3 = ttk.Frame(controls_frame)
        row3.pack(fill=tk.X)
        
        self.start_btn = ttk.Button(row3, text="Start Detection", command=self._start_detection)
        self.start_btn.pack(side=tk.LEFT, padx=(0, 5))
        
        self.stop_btn = ttk.Button(row3, text="Stop Detection", command=self._stop_detection, state="disabled")
        self.stop_btn.pack(side=tk.LEFT, padx=(0, 5))
        
        ttk.Button(row3, text="Refresh Plugins", command=self._refresh_plugins).pack(side=tk.LEFT, padx=(0, 5))
        ttk.Button(row3, text="Detect Cameras", command=self._detect_cameras).pack(side=tk.LEFT)
        
        # Status label
        self.status_label = ttk.Label(controls_frame, text="Ready - Select plugin and camera to start")
        self.status_label.pack(fill=tk.X, pady=(10, 0))
        
        # Bind events
        confidence_scale.configure(command=self._on_confidence_change)
        self.plugin_combo.bind('<<ComboboxSelected>>', self._on_plugin_change)
        self.camera_combo.bind('<<ComboboxSelected>>', self._on_camera_change)
    
    def _create_video_panel(self, parent: ttk.Frame) -> None:
        """Create video display panel"""
        video_frame = ttk.LabelFrame(parent, text="Live Detection Feed", padding="10")
        video_frame.pack(fill=tk.BOTH, expand=True, pady=(0, 10))
        
        # Video display
        self.video_label = tk.Label(video_frame, text="Select camera and start detection", 
                                  bg="black", fg="white", font=("Arial", 14))
        self.video_label.pack(fill=tk.BOTH, expand=True)
    
    def _create_results_panel(self, parent: ttk.Frame) -> None:
        """Create detection results panel"""
        results_frame = ttk.LabelFrame(parent, text="Detection Results", padding="10")
        results_frame.pack(fill=tk.X)
        
        # Results text area
        self.results_text = tk.Text(results_frame, height=6, wrap=tk.WORD)
        scrollbar = ttk.Scrollbar(results_frame, orient=tk.VERTICAL, command=self.results_text.yview)
        self.results_text.configure(yscrollcommand=scrollbar.set)
        
        self.results_text.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        
        self.results_text.insert(tk.END, "Detection results will appear here...\n")
    
    # Event handlers
    def _on_confidence_change(self, value):
        """Handle confidence threshold change"""
        conf_val = float(value)
        self.confidence_label.config(text=f"{conf_val:.2f}")
    
    def _on_plugin_change(self, event):
        """Handle plugin selection change with debug"""
        plugin_name = self.plugin_var.get()
        print(f"🔍 DEBUG: Plugin selected: {plugin_name}")
        
        if plugin_name and 'plugin_selected' in self.callbacks:
            print(f"🔍 DEBUG: Calling plugin_selected callback with {plugin_name}")
            self.callbacks['plugin_selected'](plugin_name)
        else:
            print("⚠️ DEBUG: No plugin_selected callback or no plugin name")
    
    def _on_camera_change(self, event):
        """Handle camera selection change"""
        pass  # Camera handling is done in start_detection
    
    def _refresh_plugins(self):
        """Refresh available detection plugins"""
        print("🔍 DEBUG: _refresh_plugins() called")
        if 'refresh_plugins' in self.callbacks:
            self.callbacks['refresh_plugins']()
        else:
            print("❌ DEBUG: No refresh_plugins callback found")
    
    def _detect_cameras(self):
        """Detect available cameras with debug output"""
        print("🔍 DEBUG: _detect_cameras() called")
        import platform
        
        available_cameras = []
        is_macos = platform.system() == "Darwin"
        print(f"🔍 DEBUG: Running on {platform.system()}")
        
        # Use proper backend for macOS
        backend = cv2.CAP_AVFOUNDATION if is_macos else cv2.CAP_ANY
        print(f"🔍 DEBUG: Using backend: {backend}")
        
        for i in range(3):
            print(f"🔍 DEBUG: Testing camera {i}...")
            try:
                cap = cv2.VideoCapture(i, backend)
                print(f"🔍 DEBUG: VideoCapture({i}, {backend}) created")
                
                if cap.isOpened():
                    print(f"🔍 DEBUG: Camera {i} opened successfully")
                    ret, frame = cap.read()
                    print(f"🔍 DEBUG: cap.read() returned ret={ret}, frame shape={frame.shape if ret else 'None'}")
                    
                    if ret and frame is not None:
                        camera_name = f"Camera {i}"
                        available_cameras.append(camera_name)
                        print(f"✅ DEBUG: Added {camera_name} to available_cameras")
                    else:
                        print(f"❌ DEBUG: Camera {i} opened but can't read frames")
                    cap.release()
                    print(f"🔍 DEBUG: Released camera {i}")
                else:
                    print(f"❌ DEBUG: Camera {i} failed to open")
                    cap.release()
            except Exception as e:
                print(f"❌ DEBUG: Exception testing camera {i}: {e}")
        
        print(f"🔍 DEBUG: Final available_cameras list: {available_cameras}")
        
        # Update dropdown
        if available_cameras:
            print(f"🔍 DEBUG: Setting combo values to: {available_cameras}")
            self.camera_combo['values'] = available_cameras
            self.camera_combo.current(0)
            print(f"🔍 DEBUG: Combo values after setting: {self.camera_combo['values']}")
            self.update_status("Cameras detected successfully")
            print("✅ DEBUG: Camera detection successful")
        else:
            print("❌ DEBUG: No cameras found, setting 'No cameras found'")
            self.camera_combo['values'] = ["No cameras found"]
            self.update_status("No cameras detected")
        
        print("🔍 DEBUG: _detect_cameras() completed")
    
    def _start_detection(self):
        """Start object detection with proper settings"""
        plugin_name = self.plugin_var.get()
        camera_selection = self.camera_var.get()
        
        print(f"🔍 DEBUG: Starting detection with plugin={plugin_name}, camera={camera_selection}")
        
        if not plugin_name:
            self.update_status("Please select a detection plugin")
            return
        
        if not camera_selection or camera_selection == "No cameras found":
            self.update_status("Please select a camera")
            return
        
        # Extract camera index
        try:
            cam_index = int(camera_selection.split()[-1])
        except:
            cam_index = 0
        
        print(f"🔍 DEBUG: Using camera index {cam_index}")
        
        # Initialize camera with proper backend
        import platform
        backend = cv2.CAP_AVFOUNDATION if platform.system() == "Darwin" else cv2.CAP_ANY
        self.camera = cv2.VideoCapture(cam_index, backend)
        
        if not self.camera.isOpened():
            self.update_status("Failed to open camera")
            return
        
        # Test camera
        ret, test_frame = self.camera.read()
        if not ret:
            self.update_status("Camera opened but cannot read frames")
            self.camera.release()
            self.camera = None
            return
        
        print(f"✅ DEBUG: Camera working, frame shape: {test_frame.shape}")
        
        # Start detection
        self.is_detecting = True
        self.start_btn.config(state="disabled")
        self.stop_btn.config(state="normal")
        
        # Start detection thread
        self.detection_thread = threading.Thread(target=self._detection_loop, daemon=True)
        self.detection_thread.start()
        
        self.update_status(f"Detection started with {plugin_name}")
        
        # Configure plugin settings for bottle detection
        if 'detection_started' in self.callbacks:
            print(f"🔍 DEBUG: Calling detection_started callback")
            self.callbacks['detection_started'](plugin_name, cam_index)
        
        # Also update plugin settings for bottle detection
        if 'update_detection_settings' in self.callbacks:
            settings = {
                'confidence_threshold': self.confidence_var.get(),
                'target_classes': [39],  # COCO class 39 = bottle
                'max_objects': self.max_objects_var.get()
            }
            print(f"🔍 DEBUG: Updating detection settings: {settings}")
            self.callbacks['update_detection_settings'](settings)
    
    def _stop_detection(self):
        """Stop object detection"""
        self.is_detecting = False
        
        if self.camera:
            self.camera.release()
            self.camera = None
        
        self.start_btn.config(state="normal")
        self.stop_btn.config(state="disabled")
        
        # Clear video display
        self.video_label.config(image="", text="Detection stopped")
        
        self.update_status("Detection stopped")
        
        if 'detection_stopped' in self.callbacks:
            self.callbacks['detection_stopped']()
    
    def _detection_loop(self):
        """Main detection loop with aspect ratio fix and detection debug"""
        while self.is_detecting and self.camera:
            ret, frame = self.camera.read()
            if not ret:
                continue
            
            # Store current frame
            self.current_frame = frame.copy()
            original_height, original_width = frame.shape[:2]
            
            # Get detections from controller
            detections = []
            if 'detect_frame' in self.callbacks:
                try:
                    detections = self.callbacks['detect_frame'](frame)
                    print(f"🔍 DEBUG: Got {len(detections) if detections else 0} detections")
                    
                    if detections:
                        frame = self._draw_detections(frame, detections)
                        self._update_results(detections)
                except Exception as e:
                    print(f"❌ Detection error: {e}")
                    import traceback
                    traceback.print_exc()
            else:
                print("⚠️ DEBUG: No detect_frame callback registered")
            
            # Convert to display format
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frame_pil = Image.fromarray(frame_rgb)
            
            # FIX: Maintain aspect ratio when resizing
            display_width = 640
            display_height = 480
            
            # Calculate aspect ratio
            aspect_ratio = original_width / original_height
            
            if aspect_ratio > (display_width / display_height):
                # Wide image - fit to width
                new_width = display_width
                new_height = int(display_width / aspect_ratio)
            else:
                # Tall image - fit to height
                new_height = display_height
                new_width = int(display_height * aspect_ratio)
            
            # Resize maintaining aspect ratio
            frame_pil = frame_pil.resize((new_width, new_height), Image.Resampling.LANCZOS)
            
            # Convert to tkinter format
            frame_tk = ImageTk.PhotoImage(frame_pil)
            
            # Update display (thread-safe)
            self.video_label.after(0, lambda: self._update_video_display(frame_tk))
            
            time.sleep(0.03)  # ~30 FPS
    
    def _draw_detections(self, frame, detections):
        """Draw detection bounding boxes or segmentation masks"""
        for i, detection in enumerate(detections):
            
            # Priority 1: Draw segmentation mask if available
            if hasattr(detection, 'segmentation_mask') and detection.segmentation_mask is not None:
                mask = detection.segmentation_mask
                
                # Create colored overlay
                color = (0, 255, 0)  # Green
                overlay = frame.copy()
                overlay[mask] = color
                
                # Blend with original frame
                cv2.addWeighted(frame, 0.7, overlay, 0.3, 0, frame)
                
                # Optional: draw bbox outline for clarity
                if hasattr(detection, 'bounding_box') and detection.bounding_box:
                    bbox = detection.bounding_box
                    x1, y1 = int(bbox.x), int(bbox.y)
                    x2, y2 = int(bbox.x + bbox.width), int(bbox.y + bbox.height)
                    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 1)  # Thin outline
            
            # Priority 2: Draw bounding box if no mask
            elif hasattr(detection, 'bounding_box') and detection.bounding_box:
                bbox = detection.bounding_box
                x1, y1 = int(bbox.x), int(bbox.y)
                x2, y2 = int(bbox.x + bbox.width), int(bbox.y + bbox.height)
                
                # Draw thick bounding box
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            
            # Draw label for both cases
            label = f"{detection.class_name}: {detection.confidence:.2f}"
            label_y = int(detection.bounding_box.y - 5) if detection.bounding_box else 20
            label_x = int(detection.bounding_box.x) if detection.bounding_box else 10
            
            cv2.putText(frame, label, (label_x, label_y), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
        
        return frame
    
    def _update_video_display(self, frame_tk):
        """Update video display (called from main thread)"""
        if self.video_label:
            self.video_label.config(image=frame_tk, text="")
            self.video_label.image = frame_tk  # Keep reference
    
    def _update_results(self, detections):
        """Update detection results display"""
        if not detections:
            return
        
        results_text = f"[{time.strftime('%H:%M:%S')}] Detected {len(detections)} objects:\n"
        for i, detection in enumerate(detections):
            results_text += f"  {i+1}. {detection.class_name} ({detection.confidence:.2f})\n"
        
        # Update results (thread-safe)
        self.results_text.after(0, lambda: self._append_results(results_text))
    
    def _append_results(self, text):
        """Append text to results display"""
        self.results_text.insert(tk.END, text)
        self.results_text.see(tk.END)
        
        # Keep only last 50 lines
        lines = self.results_text.get("1.0", tk.END).split('\n')
        if len(lines) > 50:
            self.results_text.delete("1.0", f"{len(lines)-50}.0")
    
    # Public interface methods
    def update_plugin_list(self, plugins: List[str]) -> None:
        """Update available detection plugins"""
        self.plugin_combo['values'] = plugins
        if plugins:
            self.plugin_combo.current(0)
    
    def update_status(self, message: str) -> None:
        """Update status message"""
        self.status_label.config(text=message)
    
    def get_detection_settings(self) -> Dict[str, Any]:
        """Get current detection settings"""
        return {
            'confidence_threshold': self.confidence_var.get(),
            'max_objects': self.max_objects_var.get(),
            'plugin': self.plugin_var.get(),
            'camera': self.camera_var.get()
        }
    
    def cleanup(self) -> None:
        """Cleanup resources"""
        self.is_detecting = False
        if self.camera:
            self.camera.release()