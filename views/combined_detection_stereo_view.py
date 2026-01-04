# views/combined_detection_stereo_view.py
"""
Combined Detection + Stereo Vision View
Shows regional disparity maps for detected objects
"""

import tkinter as tk
from tkinter import ttk, filedialog, messagebox
import cv2
import numpy as np
from PIL import Image, ImageTk
import threading
import time
from typing import Dict, Callable, List, Optional, Any

class CombinedDetectionStereoView:
    """View for combined object detection + stereo vision processing"""
    
    def __init__(self, parent):
        self.parent = parent
        self.callbacks: Dict[str, Callable] = {}
        
        # Processing state
        self.is_processing = False
        self.current_results = []
        self.processing_stats = {}
        
        # Plugin selection
        self.selected_detection_plugin = None
        self.selected_stereo_plugin = None
        self.available_detection_plugins = []
        self.available_stereo_plugins = []
        
        # Camera selection
        self.left_camera_var = tk.StringVar()
        self.right_camera_var = tk.StringVar()
        self.available_cameras = []
        
        # Configuration
        self.region_padding_var = tk.IntVar(value=25)
        self.min_region_size_var = tk.StringVar(value="80x80")
        self.max_region_size_var = tk.StringVar(value="400x400")
        
        # UI components
        self.results_frame = None
        self.status_label = None
        self.start_button = None
        self.stop_button = None
        
        self._create_ui()
    
    def register_callback(self, event: str, callback: Callable) -> None:
        """Register callback for UI events"""
        self.callbacks[event] = callback
    
    def _create_ui(self):
        """Create the complete UI with two-column layout"""
        # Create main two-column container
        main_container = ttk.Frame(self.parent)
        main_container.pack(fill="both", expand=True)
        
        # Left column - All controls (50% width)
        left_column = ttk.Frame(main_container)
        left_column.pack(side="left", fill="both", expand=True, padx=(0, 5))
        
        # Right column - Image display (50% width) 
        right_column = ttk.Frame(main_container)
        right_column.pack(side="right", fill="both", expand=True, padx=(5, 0))
        
        # Left column content with scrollbar
        canvas_left = tk.Canvas(left_column)
        scrollbar_left = ttk.Scrollbar(left_column, orient="vertical", command=canvas_left.yview)
        self.scrollable_frame = ttk.Frame(canvas_left)
        
        self.scrollable_frame.bind(
            "<Configure>",
            lambda e: canvas_left.configure(scrollregion=canvas_left.bbox("all"))
        )
        
        canvas_left.create_window((0, 0), window=self.scrollable_frame, anchor="nw")
        canvas_left.configure(yscrollcommand=scrollbar_left.set)
        
        # Pack left column canvas and scrollbar
        canvas_left.pack(side="left", fill="both", expand=True)
        scrollbar_left.pack(side="right", fill="y")
        
        # Right column content - Image Display
        self._create_image_display(right_column)
        
        # Create all control sections in left column
        self._create_plugin_selection_section()
        self._create_camera_selection_section()
        self._create_configuration_section()
        self._create_control_section()
        self._create_status_section()
        self._create_results_table_section()
        
    def _create_image_display(self, parent):
        """Create the right column with split image display"""
        
        # Top section - Full Image with Disparity Overlay
        top_frame = ttk.LabelFrame(parent, text="Live View with Disparity Regions", padding="5")
        top_frame.pack(fill="both", expand=True, padx=10, pady=(10, 5))
        
        # Canvas for full image with disparity overlay
        self.main_image_canvas = tk.Canvas(top_frame, bg='black', height=300)
        self.main_image_canvas.pack(fill="both", expand=True)
        
        # Add initial content to main image canvas
        self.main_image_canvas.create_text(20, 20, text="Live Camera Feed", 
                                        fill="white", anchor="nw", font=('Arial', 12, 'bold'))
        self.main_image_canvas.create_text(20, 45, text="Full image with disparity map overlay on detected regions", 
                                        fill="gray", anchor="nw", font=('Arial', 9))
        
        # Bottom section - 3D Object Tracker  
        bottom_frame = ttk.LabelFrame(parent, text="3D Object Tracker", padding="5")
        bottom_frame.pack(fill="both", expand=True, padx=10, pady=(5, 10))
        
        # Canvas for 3D visualization
        self.canvas_3d = tk.Canvas(bottom_frame, bg='black', height=250)
        self.canvas_3d.pack(fill="both", expand=True)
        
        # Add initial content to 3D canvas
        self.canvas_3d.create_text(20, 20, text="3D Object Space", 
                                fill="white", anchor="nw", font=('Arial', 12, 'bold'))
        self.canvas_3d.create_text(20, 45, text="Detected objects with depth visualization", 
                                fill="gray", anchor="nw", font=('Arial', 9))
        self.canvas_3d.create_text(20, 230, text="Depth →", 
                                fill="white", anchor="sw", font=('Arial', 10))
        
    def _transform_disparity_to_original(self, disparity_map, rectified_image, original_image):
        """Transform disparity map from rectified coordinates back to original image coordinates"""
        try:
            import cv2
            import numpy as np
            
            print(f"DEBUG: Transforming disparity from rectified to original coordinates")
            print(f"  Disparity shape: {disparity_map.shape}")
            print(f"  Rectified image shape: {rectified_image.shape}")
            print(f"  Original image shape: {original_image.shape}")
            
            # If shapes already match, just resize the disparity map
            orig_h, orig_w = original_image.shape[:2]
            rect_h, rect_w = rectified_image.shape[:2]
            
            if disparity_map.shape[:2] != (orig_h, orig_w):
                # Simple resize approach - may not be perfect but should be much better aligned
                transformed_disparity = cv2.resize(disparity_map, (orig_w, orig_h))
                print(f"DEBUG: Resized disparity to match original image: {transformed_disparity.shape}")
                return transformed_disparity
            else:
                print(f"DEBUG: Disparity already matches original image size")
                return disparity_map
                
        except Exception as e:
            print(f" Error transforming disparity coordinates: {e}")
            return None
        
    def update_main_image_display(self, full_image, detected_regions=None):
        """Update the main image canvas with original image and transformed disparity overlay"""
        try:
            import cv2
            from PIL import Image, ImageTk
            
            # Clear canvas
            self.main_image_canvas.delete("all")
            
            if full_image is None:
                self.main_image_canvas.create_text(20, 20, text="No camera feed", 
                                                fill="red", anchor="nw", font=('Arial', 12))
                return
            
            # Get the synchronized disparity data
            disparity_data = self._get_full_disparity_map()
            disparity_map = None
            
            if disparity_data and isinstance(disparity_data, dict):
                if disparity_data.get('synchronized'):
                    disparity_map = disparity_data['disparity_map']
                    print("DEBUG: Using perfectly synchronized rectified image and disparity")
                else:
                    print("DEBUG: Disparity data not synchronized")
            
            # Create display image - now perfectly aligned!
            display_image = self._create_disparity_overlay_image(full_image, disparity_map)

            
            # Get canvas size
            canvas_width = self.main_image_canvas.winfo_width()
            canvas_height = self.main_image_canvas.winfo_height()
            
            if canvas_width <= 1 or canvas_height <= 1:  # Canvas not ready yet
                return
            
            # Resize image to fit canvas while maintaining aspect ratio
            h, w = display_image.shape[:2]
            aspect_ratio = w / h
            
            if aspect_ratio > (canvas_width / canvas_height):
                # Wide image - fit to width
                new_width = canvas_width - 10
                new_height = int(new_width / aspect_ratio)
            else:
                # Tall image - fit to height
                new_height = canvas_height - 10
                new_width = int(new_height * aspect_ratio)
            
            # Resize image
            resized_image = cv2.resize(display_image, (new_width, new_height))
            
            # Convert to PIL and then to PhotoImage
            pil_image = Image.fromarray(resized_image)
            photo = ImageTk.PhotoImage(pil_image)
            
            # Calculate position to center the image
            x_offset = (canvas_width - new_width) // 2
            y_offset = (canvas_height - new_height) // 2
            
            # Display image
            self.main_image_canvas.create_image(x_offset, y_offset, image=photo, anchor="nw")
            
            # Keep reference to prevent garbage collection
            if not hasattr(self, '_main_photo_refs'):
                self._main_photo_refs = []
            self._main_photo_refs.append(photo)
            
            # Draw detected regions bounding boxes on top (now aligned!)
            if detected_regions:
                self._draw_detection_bounding_boxes(detected_regions, x_offset, y_offset, new_width/w, new_height/h)
                
        except Exception as e:
            print(f"Error updating main image display: {e}")
            import traceback
            traceback.print_exc()
            
    def _create_disparity_overlay_image(self, base_image, disparity_map):
        """Create image with disparity overlay on entire image"""
        try:
            import cv2
            import numpy as np
            
            # Start with the base camera image
            if len(base_image.shape) == 3:
                display_image = cv2.cvtColor(base_image, cv2.COLOR_BGR2RGB)
            else:
                display_image = cv2.cvtColor(base_image, cv2.COLOR_GRAY2RGB)
            
            # If we have a disparity map, overlay it
            if disparity_map is not None:
                print(f"DEBUG: Overlaying full disparity map, shape: {disparity_map.shape}")
                
                # Resize disparity map to match image size if necessary
                img_height, img_width = display_image.shape[:2]
                if disparity_map.shape[:2] != (img_height, img_width):
                    disparity_map = cv2.resize(disparity_map, (img_width, img_height))
                    print(f"DEBUG: Resized disparity map to: {disparity_map.shape}")
                
                # Create valid mask for disparity values
                valid_mask = disparity_map > 0
                
                if np.any(valid_mask):
                    # FIXED: Normalize the entire disparity map, then apply mask
                    # Normalize disparity to 0-255 range
                    disparity_normalized = cv2.normalize(disparity_map, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
                    
                    # Apply colormap to the full normalized disparity
                    colored_disparity = cv2.applyColorMap(disparity_normalized, cv2.COLORMAP_JET)
                    
                    # Convert mask to 3-channel for blending
                    mask_3channel = np.stack([valid_mask, valid_mask, valid_mask], axis=2)
                    
                    # Blend with original image (50% transparency for disparity)
                    alpha = 0.5
                    
                    # Apply disparity overlay only where valid using the mask
                    display_image = display_image.astype(np.float32)
                    colored_disparity = colored_disparity.astype(np.float32)
                    
                    # Blend: original * (1 - alpha * mask) + disparity * (alpha * mask)
                    blended = display_image * (1 - alpha * mask_3channel) + colored_disparity * (alpha * mask_3channel)
                    display_image = blended.astype(np.uint8)
                    
                    # Debug: show statistics
                    valid_pixels = np.sum(valid_mask)
                    total_pixels = disparity_map.size
                    valid_percent = (valid_pixels / total_pixels) * 100
                    print(f"DEBUG: Successfully overlaid disparity - {valid_percent:.1f}% valid pixels")
                else:
                    print("DEBUG: No valid disparity data to overlay")
            else:
                print("DEBUG: No disparity map - showing camera feed only")
            
            return display_image
            
        except Exception as e:
            print(f" Error creating disparity overlay: {e}")
            import traceback
            traceback.print_exc()
            # Return original image on error
            if len(base_image.shape) == 3:
                return cv2.cvtColor(base_image, cv2.COLOR_BGR2RGB)
            else:
                return cv2.cvtColor(base_image, cv2.COLOR_GRAY2RGB)
        
        
    def _draw_detection_bounding_boxes(self, regions, x_offset, y_offset, scale_x, scale_y):
        """Draw only bounding boxes and labels for detected regions (no regional disparity)"""
        try:
            print(f"DEBUG: Drawing {len(regions)} detection bounding boxes")
            
            for i, region in enumerate(regions):
                # Get region coordinates (scaled to display size)
                x1 = int(region.get('x1', 0) * scale_x) + x_offset
                y1 = int(region.get('y1', 0) * scale_y) + y_offset  
                x2 = int(region.get('x2', 0) * scale_x) + x_offset
                y2 = int(region.get('y2', 0) * scale_y) + y_offset
                
                # Ensure coordinates are valid
                if x2 <= x1 or y2 <= y1:
                    print(f"    DEBUG: Invalid coordinates for region {i}, skipping")
                    continue
                
                # Draw bounding box
                self.main_image_canvas.create_rectangle(x1, y1, x2, y2, 
                                                    outline="yellow", width=3)
                
                # Draw label with background for better visibility
                label = f"{region.get('class_name', 'Object')} (d:{region.get('mean_depth', 0):.1f})"
                
                # Create label background
                self.main_image_canvas.create_rectangle(x1-2, y1-25, x1+len(label)*8, y1-5, 
                                                    fill="black", outline="yellow", width=1)
                
                # Draw label text
                self.main_image_canvas.create_text(x1, y1-15, text=label, 
                                                fill="yellow", anchor="w", font=('Arial', 10, 'bold'))
                
                print(f"    DEBUG: Drew bounding box for {region.get('class_name', 'Object')}")
                    
        except Exception as e:
            print(f" Error drawing detection bounding boxes: {e}")
            import traceback
            traceback.print_exc()
            
    
    def _get_full_disparity_map(self):
        """Get the full disparity map and rectified image"""
        try:
            # Get both disparity and rectified image from controller
            if 'get_full_disparity_map' in self.callbacks:
                disparity_data = self.callbacks['get_full_disparity_map']()
                if disparity_data and isinstance(disparity_data, dict):
                    return disparity_data
            
            print("DEBUG: No full disparity map available")
            return None
            
        except Exception as e:
            print(f" Error getting full disparity map: {e}")
            return None

    
    def _draw_disparity_regions(self, regions, x_offset, y_offset, scale_x, scale_y):
        """Draw disparity map overlays on detected regions with enhanced debugging"""
        try:
            print(f"DEBUG: Drawing {len(regions)} disparity regions")
            print(f"DEBUG: Offsets - x:{x_offset}, y:{y_offset}, scales - x:{scale_x:.3f}, y:{scale_y:.3f}")
            
            for i, region in enumerate(regions):
                print(f"  DEBUG: Processing region {i}: {region.get('class_name', 'Unknown')}")
                
                # Get region coordinates (scaled to display size)
                x1 = int(region.get('x1', 0) * scale_x) + x_offset
                y1 = int(region.get('y1', 0) * scale_y) + y_offset  
                x2 = int(region.get('x2', 0) * scale_x) + x_offset
                y2 = int(region.get('y2', 0) * scale_y) + y_offset
                
                print(f"    DEBUG: Scaled coordinates: ({x1},{y1}) to ({x2},{y2})")
                
                # Ensure coordinates are valid
                if x2 <= x1 or y2 <= y1:
                    print(f"    DEBUG: Invalid coordinates for region {i}, skipping")
                    continue
                
                # Draw bounding box
                self.main_image_canvas.create_rectangle(x1, y1, x2, y2, 
                                                    outline="yellow", width=2)
                print(f"    DEBUG: Drew bounding box for {region.get('class_name', 'Object')}")
                
                # Draw label
                label = f"{region.get('class_name', 'Object')} (d:{region.get('mean_depth', 0):.1f})"
                self.main_image_canvas.create_text(x1, y1-5, text=label, 
                                                fill="yellow", anchor="sw", font=('Arial', 9, 'bold'))
                print(f"    DEBUG: Drew label: {label}")
                
                # If disparity data available, overlay it
                if 'disparity_map' in region and region['disparity_map'] is not None:
                    print(f"    DEBUG: Overlaying disparity map for {region.get('class_name', 'Object')}")
                    self._overlay_disparity_map(region['disparity_map'], x1, y1, x2, y2)
                else:
                    print(f"    DEBUG: No disparity map available for {region.get('class_name', 'Object')}")
                    # Draw a placeholder to show the region is detected
                    self.main_image_canvas.create_rectangle(x1+2, y1+2, x2-2, y2-2, 
                                                        outline="cyan", width=1, stipple="gray50")
                    
        except Exception as e:
            print(f" Error drawing disparity regions: {e}")
            import traceback
            traceback.print_exc()

            
    def _overlay_disparity_map(self, disparity_map, x1, y1, x2, y2):
        """Overlay disparity map visualization on a specific region with debugging"""
        try:
            print(f"    DEBUG: Overlaying disparity map - shape: {disparity_map.shape if hasattr(disparity_map, 'shape') else 'unknown'}")
            
            import cv2
            from PIL import Image, ImageTk
            
            if disparity_map is None or disparity_map.size == 0:
                print("    DEBUG: Disparity map is None or empty")
                return
                
            # Normalize disparity map to 0-255
            normalized = cv2.normalize(disparity_map, None, 0, 255, cv2.NORM_MINMAX)
            print(f"    DEBUG: Normalized disparity range: {normalized.min():.1f} to {normalized.max():.1f}")
            
            # Apply colormap (e.g., JET colormap for better visualization)
            colored_disparity = cv2.applyColorMap(normalized.astype(np.uint8), cv2.COLORMAP_JET)
            
            # Resize to fit the region
            region_width = x2 - x1
            region_height = y2 - y1
            
            print(f"    DEBUG: Region size: {region_width}x{region_height}")
            
            if region_width > 0 and region_height > 0:
                resized_disparity = cv2.resize(colored_disparity, (region_width, region_height))
                
                # Convert to PIL and PhotoImage
                rgb_disparity = cv2.cvtColor(resized_disparity, cv2.COLOR_BGR2RGB)
                pil_disparity = Image.fromarray(rgb_disparity)
                
                # Make it semi-transparent by adding alpha channel
                pil_disparity = pil_disparity.convert("RGBA")
                # Apply transparency
                alpha = pil_disparity.split()[-1]
                alpha = alpha.point(lambda p: int(p * 0.5))  # 50% transparency
                pil_disparity.putalpha(alpha)
                
                photo_disparity = ImageTk.PhotoImage(pil_disparity)
                
                # Overlay on canvas
                self.main_image_canvas.create_image(x1, y1, image=photo_disparity, anchor="nw")
                print(f"    DEBUG: Successfully overlaid disparity map")
                
                # Keep reference
                if not hasattr(self, '_disparity_photo_refs'):
                    self._disparity_photo_refs = []
                self._disparity_photo_refs.append(photo_disparity)
                
            else:
                print(f"    DEBUG: Invalid region size: {region_width}x{region_height}")
                
        except Exception as e:
            print(f" Error overlaying disparity map: {e}")
            import traceback
            traceback.print_exc()

            
    def get_current_camera_feed_with_detections(self):
        """Get synchronized rectified camera feed with detections"""
        try:
            print("DEBUG: Getting synchronized camera feed and detections...")
            
            # Get current detection results  
            results = []
            if 'get_enhanced_detections' in self.callbacks:
                results = self.callbacks['get_enhanced_detections']()
                print(f"DEBUG: Got {len(results) if results else 0} detection results")
            
            # Get synchronized rectified frame from the same disparity computation
            disparity_data = self._get_full_disparity_map()
            
            if disparity_data and isinstance(disparity_data, dict) and disparity_data.get('synchronized'):
                rectified_frame = disparity_data['rectified_left_image']
                print(f"DEBUG: Using synchronized rectified frame: {rectified_frame.shape}")
                return rectified_frame, results
            else:
                print("DEBUG: No synchronized rectified frame available")
                return None, results
            
        except Exception as e:
            print(f" Error getting synchronized camera feed: {e}")
            return None, []

    def update_live_display(self):
        """Update the live display with current camera feed and detections"""
        try:
            print("DEBUG: update_live_display called")
            
            # Get current camera feed and detection results
            camera_frame, detection_results = self.get_current_camera_feed_with_detections()
            
            if camera_frame is not None:
                print("DEBUG: Got camera frame, updating display...")
                
                # Convert detection results to region format for display
                detected_regions = []
                
                if detection_results:
                    print(f"DEBUG: Processing {len(detection_results)} detection results")
                    for i, result in enumerate(detection_results):
                        try:
                            if isinstance(result, dict):
                                # Extract bounding box coordinates properly
                                bbox = result.get('bounding_box', {})
                                
                                if isinstance(bbox, dict):
                                    x1 = bbox.get('x', bbox.get('x1', bbox.get('left', 0)))
                                    y1 = bbox.get('y', bbox.get('y1', bbox.get('top', 0)))
                                    x2 = bbox.get('x2', x1 + bbox.get('width', 100))
                                    y2 = bbox.get('y2', y1 + bbox.get('height', 100))
                                else:
                                    x1 = result.get('x1', result.get('x', 0))
                                    y1 = result.get('y1', result.get('y', 0))
                                    x2 = result.get('x2', x1 + result.get('width', 100))
                                    y2 = result.get('y2', y1 + result.get('height', 100))
                                
                                region_info = {
                                    'x1': x1, 'y1': y1, 'x2': x2, 'y2': y2,
                                    'class_name': result.get('class_name', 'Object'),
                                    'confidence': result.get('confidence', 0),
                                    'mean_depth': result.get('depth_info', {}).get('mean_disparity', 0),
                                }
                                detected_regions.append(region_info)
                                
                        except Exception as e:
                            print(f"DEBUG: Error processing result {i}: {e}")
                
                # Update the main image display with proper alignment
                self.update_main_image_display(camera_frame, detected_regions)
                
            else:
                print("DEBUG: No camera frame available")
                
        except Exception as e:
            print(f" Error updating live display: {e}")
            import traceback
            traceback.print_exc()

         
    def _create_results_table_section(self):
        """Create only the detection results table (no image display)"""
        section_frame = ttk.LabelFrame(self.scrollable_frame, text="Detection Results", padding="10")
        section_frame.pack(fill="x", padx=10, pady=5)
        
        # Results will be populated dynamically
        self.results_frame = ttk.Frame(section_frame)
        self.results_frame.pack(fill="both", expand=True)
        
        # Initial message
        ttk.Label(self.results_frame, text="No results yet - start processing to see detected objects").pack(pady=10)
    
    def _create_plugin_selection_section(self):
        """Create plugin selection controls"""
        section_frame = ttk.LabelFrame(self.scrollable_frame, text="Plugin Selection", padding="10")
        section_frame.pack(fill="x", padx=10, pady=5)
        
        # Detection plugin selection
        ttk.Label(section_frame, text="Object Detection Plugin:").grid(row=0, column=0, sticky="w")
        self.detection_plugin_var = tk.StringVar()
        self.detection_combo = ttk.Combobox(section_frame, textvariable=self.detection_plugin_var, 
                                          width=30, state="readonly")
        self.detection_combo.grid(row=0, column=1, padx=(10, 5), sticky="ew")
        
        ttk.Button(section_frame, text="Refresh", 
                  command=self._refresh_detection_plugins).grid(row=0, column=2, padx=5)
        
        # Stereo plugin selection
        ttk.Label(section_frame, text="Stereo Vision Plugin:").grid(row=1, column=0, sticky="w", pady=(10, 0))
        self.stereo_plugin_var = tk.StringVar()
        self.stereo_combo = ttk.Combobox(section_frame, textvariable=self.stereo_plugin_var, 
                                       width=30, state="readonly")
        self.stereo_combo.grid(row=1, column=1, padx=(10, 5), pady=(10, 0), sticky="ew")
        
        ttk.Button(section_frame, text="Refresh", 
                  command=self._refresh_stereo_plugins).grid(row=1, column=2, padx=5, pady=(10, 0))
        
        # Initialize plugins button
        ttk.Button(section_frame, text="Initialize Combined Plugin", 
                  command=self._initialize_combined_plugin).grid(row=2, column=0, columnspan=3, pady=(15, 0))
        
        section_frame.columnconfigure(1, weight=1)
    
    def _create_camera_selection_section(self):
        """Create camera selection controls"""
        section_frame = ttk.LabelFrame(self.scrollable_frame, text="Camera Configuration", padding="10")
        section_frame.pack(fill="x", padx=10, pady=5)
        
        # Camera detection
        ttk.Button(section_frame, text="Detect Cameras", 
                  command=self._detect_cameras).grid(row=0, column=0, columnspan=3, pady=(0, 10))
        
        # Left camera
        ttk.Label(section_frame, text="Left Camera:").grid(row=1, column=0, sticky="w")
        self.left_camera_combo = ttk.Combobox(section_frame, textvariable=self.left_camera_var, 
                                            width=15, state="readonly")
        self.left_camera_combo.grid(row=1, column=1, padx=(10, 5), sticky="ew")
        
        # Right camera
        ttk.Label(section_frame, text="Right Camera:").grid(row=1, column=2, sticky="w", padx=(20, 0))
        self.right_camera_combo = ttk.Combobox(section_frame, textvariable=self.right_camera_var, 
                                             width=15, state="readonly")
        self.right_camera_combo.grid(row=1, column=3, padx=(10, 5), sticky="ew")
        
        # Set cameras button
        ttk.Button(section_frame, text="Set Stereo Cameras", 
                  command=self._set_stereo_cameras).grid(row=2, column=0, columnspan=4, pady=(10, 0))
        ttk.Button(section_frame, text="Load Stereo Calibration", 
          command=self._load_calibration).grid(row=3, column=0, columnspan=4, pady=(10, 0))
        
        section_frame.columnconfigure(1, weight=1)
        section_frame.columnconfigure(3, weight=1)
    
    def _create_configuration_section(self):
        """Create configuration controls"""
        section_frame = ttk.LabelFrame(self.scrollable_frame, text="Processing Configuration", padding="10")
        section_frame.pack(fill="x", padx=10, pady=5)
        
        # Region padding
        ttk.Label(section_frame, text="Region Padding (pixels):").grid(row=0, column=0, sticky="w")
        padding_spinbox = ttk.Spinbox(section_frame, from_=0, to=100, width=10,
                                    textvariable=self.region_padding_var)
        padding_spinbox.grid(row=0, column=1, padx=(10, 5), sticky="w")
        
        # Min region size
        ttk.Label(section_frame, text="Min Region Size:").grid(row=0, column=2, sticky="w", padx=(20, 0))
        min_size_entry = ttk.Entry(section_frame, textvariable=self.min_region_size_var, width=10)
        min_size_entry.grid(row=0, column=3, padx=(10, 5), sticky="w")
        
        # Max region size
        ttk.Label(section_frame, text="Max Region Size:").grid(row=1, column=0, sticky="w", pady=(10, 0))
        max_size_entry = ttk.Entry(section_frame, textvariable=self.max_region_size_var, width=10)
        max_size_entry.grid(row=1, column=1, padx=(10, 5), pady=(10, 0), sticky="w")
        
        # Apply configuration button
        ttk.Button(section_frame, text="Apply Configuration", 
                  command=self._apply_configuration).grid(row=1, column=2, columnspan=2, 
                                                         padx=(20, 0), pady=(10, 0))
    
    def _load_calibration(self):
        """Load stereo calibration file"""
        from tkinter import filedialog
        
        filename = filedialog.askopenfilename(
            title="Load Stereo Calibration",
            filetypes=[("YAML files", "*.yaml"), ("JSON files", "*.json"), ("All files", "*.*")]
        )
        
        if filename and 'load_calibration' in self.callbacks:
            success = self.callbacks['load_calibration'](filename)
            if success:
                self.status_label.config(text=f"Calibration loaded: {filename}")
            else:
                self.status_label.config(text="Failed to load calibration")
            
    def _create_control_section(self):
        """Create processing control buttons"""
        section_frame = ttk.LabelFrame(self.scrollable_frame, text="Processing Controls", padding="10")
        section_frame.pack(fill="x", padx=10, pady=5)
        
        # Control buttons
        button_frame = ttk.Frame(section_frame)
        button_frame.pack(fill="x")
        
        self.start_button = ttk.Button(button_frame, text="Start Live Processing", 
                                     command=self._start_processing, state="disabled")
        self.start_button.pack(side="left", padx=(0, 5))
        
        self.stop_button = ttk.Button(button_frame, text="Stop Processing", 
                                    command=self._stop_processing, state="disabled")
        self.stop_button.pack(side="left", padx=5)
        
        ttk.Button(button_frame, text="Process Single Pair", 
                  command=self._process_single_pair).pack(side="left", padx=5)
        
        ttk.Button(button_frame, text="Export Results", 
                  command=self._export_results).pack(side="right", padx=5)
    
    def _create_status_section(self):
        """Create status display"""
        section_frame = ttk.LabelFrame(self.scrollable_frame, text="Status", padding="10")
        section_frame.pack(fill="x", padx=10, pady=5)
        
        self.status_label = ttk.Label(section_frame, text="Ready - Select plugins and cameras to start")
        self.status_label.pack(anchor="w")
        
        # Stats frame
        stats_frame = ttk.Frame(section_frame)
        stats_frame.pack(fill="x", pady=(10, 0))
        
        self.stats_labels = {
            'total_time': ttk.Label(stats_frame, text="Total Time: --"),
            'detection_time': ttk.Label(stats_frame, text="Detection: --"),
            'stereo_time': ttk.Label(stats_frame, text="Stereo: --"),
            'regions_processed': ttk.Label(stats_frame, text="Regions: --")
        }
        
        for i, (key, label) in enumerate(self.stats_labels.items()):
            label.grid(row=0, column=i, padx=(0, 20), sticky="w")
    
    def _create_results_section(self):
        """Create results display"""
        section_frame = ttk.LabelFrame(self.scrollable_frame, text="Detection Results with Depth", padding="10")
        section_frame.pack(fill="both", expand=True, padx=10, pady=5)
        
        viewer_frame = ttk.Frame(section_frame)
        viewer_frame.pack(side="right", fill="both", expand=True, padx=(10, 0))
        
        ttk.Label(viewer_frame, text="3D Object Tracker").pack()
        
        self.canvas_3d = tk.Canvas(viewer_frame, width=400, height=300, bg='black')
        self.canvas_3d.pack(fill="both", expand=True)
        self.canvas_3d.create_text(20, 20, text="3D Object Space", fill="white", anchor="nw")
        self.canvas_3d.create_text(20, 280, text="Depth →", fill="white", anchor="sw")

        # Results will be populated dynamically
        self.results_frame = ttk.Frame(section_frame)
        self.results_frame.pack(fill="both", expand=True)
        
        # Initial message
        ttk.Label(self.results_frame, text="No results yet - start processing to see detected objects with depth info").pack(pady=20)
    
    
    def _draw_object_image(self, image, x_pos, y_pos, scale, object_name, depth):
        """Draw detected object image on canvas"""
        try:
            import cv2
            from PIL import Image, ImageTk
            
            # Resize image based on scale
            height, width = image.shape[:2]
            new_width = int(width * scale)
            new_height = int(height * scale)
            
            if new_width > 0 and new_height > 0:
                # Resize image
                resized = cv2.resize(image, (new_width, new_height))
                
                # Convert BGR to RGB
                rgb_image = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
                
                # Convert to PIL and then to PhotoImage
                pil_image = Image.fromarray(rgb_image)
                photo = ImageTk.PhotoImage(pil_image)
                
                # Draw image on canvas
                self.canvas_3d.create_image(x_pos, y_pos, image=photo, anchor="nw")
                
                # Keep reference to prevent garbage collection
                if not hasattr(self, '_photo_refs'):
                    self._photo_refs = []
                self._photo_refs.append(photo)
                
                # Add label
                self.canvas_3d.create_text(x_pos, y_pos - 15, text=f"{object_name} (d:{depth:.1f})", 
                                        fill="yellow", anchor="nw", font=('Arial', 8))
                
        except Exception as e:
            print(f"Error drawing object image: {e}")
            # Fallback - just draw a rectangle
            self.canvas_3d.create_rectangle(x_pos, y_pos, x_pos + 50, y_pos + 50, 
                                        fill="red", outline="white")
            self.canvas_3d.create_text(x_pos + 25, y_pos + 25, text=object_name, 
                                    fill="white", anchor="center")
        
        
    def _update_3d_scene(self, results):
        """Show detected object images in 3D space"""
        if not hasattr(self, 'canvas_3d'):
            return
            
        # Clear canvas
        self.canvas_3d.delete("all")
        self._photo_refs = []  # Clear photo references
        
        # Redraw axis labels
        self.canvas_3d.create_text(20, 20, text="3D Object Space", fill="white", anchor="nw")
        self.canvas_3d.create_text(20, 280, text="Depth →", fill="white", anchor="sw")
        
        # Get cropped images
        if 'get_cropped_images' in self.callbacks:
            cropped_objects = self.callbacks['get_cropped_images']()
            
            for i, obj in enumerate(cropped_objects):
                # Calculate position based on depth
                depth = obj['depth_stats']['mean_disparity']
                x_pos = 50 + (depth * 2)  # Deeper objects move right
                y_pos = 50 + (i * 60)     # Stack objects vertically
                
                # Scale image based on depth (closer = larger)
                scale = max(0.3, 1.0 - (depth / 100))
                
                # Convert image for tkinter and draw
                self._draw_object_image(obj['image'], x_pos, y_pos, scale, obj['detection'].class_name, depth)
    
    # Callback methods
    def _refresh_detection_plugins(self):
        """Refresh available detection plugins"""
        print("DEBUG: _refresh_detection_plugins() called in combined view")
        if 'refresh_detection_plugins' in self.callbacks:
            print("DEBUG: Calling refresh_detection_plugins callback")
            self.callbacks['refresh_detection_plugins']()
        else:
            print("DEBUG: No refresh_detection_plugins callback registered!")
    
    def _refresh_stereo_plugins(self):
        """Refresh available stereo plugins"""
        print("DEBUG: _refresh_stereo_plugins() called in combined view")
        if 'refresh_stereo_plugins' in self.callbacks:
            print("DEBUG: Calling refresh_stereo_plugins callback")
            self.callbacks['refresh_stereo_plugins']()
        else:
            print("DEBUG: No refresh_stereo_plugins callback registered!")    
    def _initialize_combined_plugin(self):
        """Initialize the combined plugin with selected plugins"""
        detection_plugin = self.detection_plugin_var.get()
        stereo_plugin = self.stereo_plugin_var.get()
        
        if not detection_plugin or not stereo_plugin:
            messagebox.showwarning("Missing Selection", "Please select both detection and stereo plugins")
            return
        
        config = self._get_current_config()
        
        if 'initialize_combined_plugin' in self.callbacks:
            success = self.callbacks['initialize_combined_plugin'](detection_plugin, stereo_plugin, config)
            if success:
                self.status_label.config(text=f"Combined plugin initialized: {detection_plugin} + {stereo_plugin}")
                self._enable_controls()
            else:
                self.status_label.config(text="Failed to initialize combined plugin")
    
    def _detect_cameras(self):
        """Detect available cameras"""
        if 'detect_cameras' in self.callbacks:
            self.callbacks['detect_cameras']()
        
        if 'get_available_cameras' in self.callbacks:
            cameras = self.callbacks['get_available_cameras']()
            self._update_camera_lists(cameras)
    
    def _set_stereo_cameras(self):
        """Set the stereo camera pair"""
        left_camera = self.left_camera_var.get()
        right_camera = self.right_camera_var.get()
        
        if not left_camera or not right_camera:
            messagebox.showwarning("Missing Selection", "Please select both left and right cameras")
            return
        
        if left_camera == right_camera:
            messagebox.showwarning("Invalid Selection", "Left and right cameras must be different")
            return
        
        try:
            left_id = int(left_camera.split(':')[0])
            right_id = int(right_camera.split(':')[0])
            
            if 'set_stereo_cameras' in self.callbacks:
                success = self.callbacks['set_stereo_cameras'](left_id, right_id)
                if success:
                    self.status_label.config(text=f"Stereo cameras set: Left={left_id}, Right={right_id}")
                else:
                    self.status_label.config(text="Failed to set stereo cameras")
        except ValueError:
            messagebox.showerror("Error", "Invalid camera selection format")
    
    def _apply_configuration(self):
        """Apply current configuration"""
        config = self._get_current_config()
        if 'update_config' in self.callbacks:
            self.callbacks['update_config'](config)
            self.status_label.config(text="Configuration updated")
    
    def _start_processing(self):
        """Start live processing"""
        if 'start_live_processing' in self.callbacks:
            success = self.callbacks['start_live_processing']()
            if success:
                self.is_processing = True
                self.start_button.config(state="disabled")
                self.stop_button.config(state="normal")
                self.status_label.config(text="Live processing started...")
                
                # Start updating results
                self._update_results_loop()
    
    def _stop_processing(self):
        """Stop live processing"""
        if 'stop_live_processing' in self.callbacks:
            self.callbacks['stop_live_processing']()
        
        self.is_processing = False
        self.start_button.config(state="normal")
        self.stop_button.config(state="disabled")
        self.status_label.config(text="Processing stopped")
    
    def _process_single_pair(self):
        """Process a single stereo image pair"""
        left_file = filedialog.askopenfilename(title="Select Left Image", 
                                             filetypes=[("Image files", "*.jpg *.jpeg *.png *.bmp")])
        if not left_file:
            return
        
        right_file = filedialog.askopenfilename(title="Select Right Image",
                                              filetypes=[("Image files", "*.jpg *.jpeg *.png *.bmp")])
        if not right_file:
            return
        
        # Load images
        left_image = cv2.imread(left_file)
        right_image = cv2.imread(right_file)
        
        if left_image is None or right_image is None:
            messagebox.showerror("Error", "Failed to load one or both images")
            return
        
        # Convert BGR to RGB
        left_rgb = cv2.cvtColor(left_image, cv2.COLOR_BGR2RGB)
        right_rgb = cv2.cvtColor(right_image, cv2.COLOR_BGR2RGB)
        
        if 'process_single_pair' in self.callbacks:
            try:
                results = self.callbacks['process_single_pair'](left_rgb, right_rgb)
                self._display_single_results(results)
                self.status_label.config(text=f"Processed single pair: {len(results)} regions found")
            except Exception as e:
                messagebox.showerror("Processing Error", f"Failed to process images: {e}")
    
    def _export_results(self):
        """Export current results"""
        if not self.current_results:
            messagebox.showinfo("No Results", "No results to export")
            return
        
        filepath = filedialog.asksaveasfilename(title="Save Results", 
                                              defaultextension=".json",
                                              filetypes=[("JSON files", "*.json")])
        if filepath:
            if 'export_results' in self.callbacks:
                success = self.callbacks['export_results'](filepath)
                if success:
                    messagebox.showinfo("Export Complete", f"Results saved to {filepath}")
    
    # Helper methods
    def _get_current_config(self):
        """Get current configuration settings"""
        try:
            min_size = tuple(map(int, self.min_region_size_var.get().split('x')))
            max_size = tuple(map(int, self.max_region_size_var.get().split('x')))
        except ValueError:
            min_size = (80, 80)
            max_size = (400, 400)
        
        return {
            'region_padding': self.region_padding_var.get(),
            'min_region_size': min_size,
            'max_region_size': max_size
        }
    
    def _enable_controls(self):
        """Enable control buttons after successful initialization"""
        self.start_button.config(state="normal")
    
    def _update_results_loop(self):
        """Update results display during live processing"""
        if self.is_processing:
            if 'get_enhanced_detections' in self.callbacks:
                results = self.callbacks['get_enhanced_detections']()
                if results != self.current_results:
                    self.current_results = results
                    self._display_results(results)
                    self._update_3d_scene(results)
            
            # Update live camera display
            self.update_live_display()
            
            if 'get_processing_stats' in self.callbacks:
                stats = self.callbacks['get_processing_stats']()
                self._update_stats_display(stats)
            
            # Schedule next update
            self.parent.after(1000, self._update_results_loop)  # Update every second
        else:
            # Even when not processing, try to show camera feed
            print("DEBUG: Not processing, but trying to show camera feed anyway...")
            self.update_live_display()
    
    def _display_results(self, results):
        """Display detection results in table format only"""
        # Clear existing results
        for widget in self.results_frame.winfo_children():
            widget.destroy()
        
        if not results:
            ttk.Label(self.results_frame, text="No objects detected").pack(pady=10)
            return
        
        # Create compact results table
        columns = ("Object", "Conf", "Min D", "Max D", "Mean D", "Valid %")
        tree = ttk.Treeview(self.results_frame, columns=columns, show="headings", height=8)
        
        # Set column widths for compact display
        column_widths = {"Object": 70, "Conf": 45, "Min D": 45, "Max D": 45, "Mean D": 45, "Valid %": 55}
        for col in columns:
            tree.heading(col, text=col)
            tree.column(col, width=column_widths.get(col, 45), minwidth=35)
        
        # Add scrollbar to tree
        scrollbar = ttk.Scrollbar(self.results_frame, orient="vertical", command=tree.yview)
        tree.configure(yscrollcommand=scrollbar.set)
        
        # Pack tree and scrollbar
        tree.pack(side="left", fill="both", expand=True)
        scrollbar.pack(side="right", fill="y")
        
        # Populate with results
        for i, result in enumerate(results):
            depth_info = result['depth_info']
            tree.insert("", "end", values=(
                result['class_name'][:10],  # Truncate long names
                f"{result['confidence']:.1f}",
                f"{depth_info['min_disparity']:.1f}",
                f"{depth_info['max_disparity']:.1f}",
                f"{depth_info['mean_disparity']:.1f}",
                f"{depth_info['valid_pixel_percentage']:.0f}%"
            ))


    
    def _display_single_results(self, results):
        """Display results from single image pair processing"""
        self.current_results = []
        for result in results:
            self.current_results.append({
                'class_name': result.detection.class_name,
                'confidence': result.detection.confidence,
                'depth_info': result.depth_stats
            })
        self._display_results(self.current_results)
    
    def _update_stats_display(self, stats):
        """Update processing statistics display"""
        if stats:
            self.stats_labels['total_time'].config(text=f"Total: {stats.get('total_processing_time_ms', 0):.1f}ms")
            self.stats_labels['detection_time'].config(text=f"Detection: {stats.get('detection_time_ms', 0):.1f}ms")
            self.stats_labels['stereo_time'].config(text=f"Stereo: {stats.get('stereo_time_ms', 0):.1f}ms")
            self.stats_labels['regions_processed'].config(text=f"Regions: {stats.get('regions_processed', 0)}")
    
    def _update_camera_lists(self, cameras):
        """Update camera selection lists"""
        self.available_cameras = cameras
        camera_options = [f"{i}: Camera {i}" for i in cameras] if cameras else []
        
        self.left_camera_combo['values'] = camera_options
        self.right_camera_combo['values'] = camera_options
        
        # Auto-select first two cameras if available
        if len(camera_options) >= 2:
            self.left_camera_var.set(camera_options[0])
            self.right_camera_var.set(camera_options[1])
    
    # Public methods for controller to call
    def update_available_plugins(self, detection_plugins: List[str], stereo_plugins: List[str]):
        """Update available plugin lists"""
        print(f"DEBUG: update_available_plugins called with detection={detection_plugins}, stereo={stereo_plugins}")
        
        self.available_detection_plugins = detection_plugins
        self.available_stereo_plugins = stereo_plugins
        
        # Update combobox values
        print(f"DEBUG: Setting detection_combo values to: {detection_plugins}")
        self.detection_combo['values'] = detection_plugins
        print(f"DEBUG: Detection combo values after setting: {self.detection_combo['values']}")
        
        print(f"DEBUG: Setting stereo_combo values to: {stereo_plugins}")
        self.stereo_combo['values'] = stereo_plugins
        print(f"DEBUG: Stereo combo values after setting: {self.stereo_combo['values']}")
        
        # Auto-select first available plugins
        if detection_plugins:
            self.detection_plugin_var.set(detection_plugins[0])
            print(f"DEBUG: Set detection plugin to: {detection_plugins[0]}")
        else:
            self.detection_plugin_var.set("")
            print("DEBUG: No detection plugins available")
            
        if stereo_plugins:
            self.stereo_plugin_var.set(stereo_plugins[0])
            print(f"DEBUG: Set stereo plugin to: {stereo_plugins[0]}")
        else:
            self.stereo_plugin_var.set("")
            print("DEBUG: No stereo plugins available")
        
        # Update status
        status_msg = f"Plugins loaded: {len(detection_plugins)} detection, {len(stereo_plugins)} stereo"
        if hasattr(self, 'status_label') and self.status_label:
            self.status_label.config(text=status_msg)
        
        print(f" Updated plugin lists: {len(detection_plugins)} detection, {len(stereo_plugins)} stereo")