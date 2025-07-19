"""
Stereo Vision View for disparity mapping and 3D reconstruction
"""
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
import cv2
import numpy as np
from PIL import Image, ImageTk
import threading
import time
from typing import Callable, Optional, Dict, Any, List, Tuple

class StereoVisionView:
    """View for stereo vision disparity mapping and 3D reconstruction"""
    
    def __init__(self, parent_frame: ttk.Frame):
        self.parent_frame = parent_frame
        self.callbacks: Dict[str, Callable] = {}
        
        # Camera and processing state
        self.is_previewing = False
        self.is_processing = False
        self.preview_thread = None
        self.current_left_frame = None
        self.current_right_frame = None
        self.current_disparity = None
        
        # UI components
        self.left_video_label: Optional[tk.Label] = None
        self.right_video_label: Optional[tk.Label] = None
        self.disparity_label: Optional[tk.Label] = None
        
        # Control variables
        self.plugin_var = tk.StringVar()
        self.plugin_status_var = tk.StringVar(value="No plugin loaded")
        self.left_camera_var = tk.StringVar()
        self.right_camera_var = tk.StringVar()
        self.calibration_status_var = tk.StringVar(value="No calibration loaded")
        
        # Algorithm parameters
        self.block_size_var = tk.IntVar(value=15)
        self.num_disparities_var = tk.IntVar(value=96)
        self.min_disparity_var = tk.IntVar(value=0)
        self.p1_var = tk.IntVar(value=8)
        self.p2_var = tk.IntVar(value=32)
        self.uniqueness_ratio_var = tk.IntVar(value=10)
        
        # Visualization parameters
        self.colormap_var = tk.StringVar(value="JET")
        self.auto_range_var = tk.BooleanVar(value=True)
        self.min_range_var = tk.IntVar(value=0)
        self.max_range_var = tk.IntVar(value=96)
        
        # Status variables
        self.status_var = tk.StringVar(value="Load plugin and calibration to start")
        self.processing_time_var = tk.StringVar(value="--")
        self.valid_pixels_var = tk.StringVar(value="--")
        self.depth_range_var = tk.StringVar(value="--")
        self.fps_var = tk.StringVar(value="--")
        
        print("🎯 StereoVisionView initializing...")
        self.setup_stereo_vision_ui()
        print("✅ StereoVisionView initialized")
    
    def register_callback(self, event: str, callback: Callable) -> None:
        """Register callback for stereo vision events"""
        self.callbacks[event] = callback
        print(f"📝 Registered stereo vision callback: {event}")
    
    def setup_stereo_vision_ui(self) -> None:
        """Setup the stereo vision interface with scroll"""
        # Create scrollable canvas
        canvas = tk.Canvas(self.parent_frame)
        scrollbar = ttk.Scrollbar(self.parent_frame, orient="vertical", command=canvas.yview)
        scrollable_frame = ttk.Frame(canvas)
        
        scrollable_frame.bind(
            "<Configure>",
            lambda e: canvas.configure(scrollregion=canvas.bbox("all"))
        )
        
        canvas.create_window((0, 0), window=scrollable_frame, anchor="nw")
        canvas.configure(yscrollcommand=scrollbar.set)
        
        canvas.pack(side="left", fill="both", expand=True)
        scrollbar.pack(side="right", fill="y")
        
        def _configure_canvas(event):
            canvas.itemconfig(canvas.find_all()[0], width=event.width)
        canvas.bind('<Configure>', _configure_canvas)
        
        # Enable mouse wheel scrolling
        def _on_mousewheel(event):
            canvas.yview_scroll(int(-1*(event.delta/120)), "units")
        canvas.bind_all("<MouseWheel>", _on_mousewheel)
        
        # Main content
        main_frame = ttk.Frame(scrollable_frame, padding="10")
        main_frame.pack(fill=tk.BOTH, expand=True)
        
        self._create_plugin_selection_panel(main_frame)
        self._create_camera_calibration_panel(main_frame)
        self._create_algorithm_parameters_panel(main_frame)
        self._create_preview_panel(main_frame)
        self._create_results_panel(main_frame)
    
    def _create_plugin_selection_panel(self, parent: ttk.Frame) -> None:
        """Create stereo vision plugin selection panel"""
        plugin_frame = ttk.LabelFrame(parent, text="🔧 Stereo Vision Plugin", padding="10")
        plugin_frame.pack(fill=tk.X, pady=(0, 10))
        
        plugin_frame.columnconfigure(1, weight=1)
        
        # Plugin selection
        ttk.Label(plugin_frame, text="Algorithm:").grid(row=0, column=0, sticky=tk.W, padx=(0, 10))
        
        self.plugin_combo = ttk.Combobox(plugin_frame, textvariable=self.plugin_var, 
                                        width=30, state="readonly")
        self.plugin_combo.grid(row=0, column=1, sticky=(tk.W, tk.E), padx=(0, 10))
        
        refresh_btn = ttk.Button(plugin_frame, text="🔄 Refresh", command=self._refresh_plugins)
        refresh_btn.grid(row=0, column=2, padx=(0, 10))
        
        load_btn = ttk.Button(plugin_frame, text="📥 Load Plugin", command=self._load_selected_plugin)
        load_btn.grid(row=0, column=3)
        
        # Plugin status
        ttk.Label(plugin_frame, text="Status:").grid(row=1, column=0, sticky=tk.W, padx=(0, 10), pady=(10, 0))
        self.plugin_status_label = ttk.Label(plugin_frame, textvariable=self.plugin_status_var, 
                                           foreground="orange")
        self.plugin_status_label.grid(row=1, column=1, columnspan=3, sticky=tk.W, pady=(10, 0))
        
        # Bind plugin selection
        self.plugin_combo.bind('<<ComboboxSelected>>', self._on_plugin_change)
    
    def _create_camera_calibration_panel(self, parent: ttk.Frame) -> None:
        """Create camera setup and calibration panel"""
        camera_frame = ttk.LabelFrame(parent, text="📹 Camera Setup & Calibration", padding="10")
        camera_frame.pack(fill=tk.X, pady=(0, 10))
        
        # Camera selection row
        camera_row = ttk.Frame(camera_frame)
        camera_row.pack(fill=tk.X, pady=(0, 10))
        
        # Left camera
        ttk.Label(camera_row, text="Left Camera:").pack(side=tk.LEFT)
        self.left_camera_combo = ttk.Combobox(camera_row, textvariable=self.left_camera_var, 
                                            width=15, state="readonly")
        self.left_camera_combo.pack(side=tk.LEFT, padx=(5, 15))
        
        # Right camera
        ttk.Label(camera_row, text="Right Camera:").pack(side=tk.LEFT)
        self.right_camera_combo = ttk.Combobox(camera_row, textvariable=self.right_camera_var,
                                             width=15, state="readonly")
        self.right_camera_combo.pack(side=tk.LEFT, padx=(5, 15))
        
        # Detect cameras button
        detect_btn = ttk.Button(camera_row, text="🔍 Detect Cameras", command=self._detect_cameras)
        detect_btn.pack(side=tk.LEFT)
        
        # Calibration row
        calibration_row = ttk.Frame(camera_frame)
        calibration_row.pack(fill=tk.X, pady=(0, 10))
        
        ttk.Label(calibration_row, text="Calibration:").pack(side=tk.LEFT)
        
        load_cal_btn = ttk.Button(calibration_row, text="📂 Load File", command=self._load_calibration_file)
        load_cal_btn.pack(side=tk.LEFT, padx=(5, 10))
        
        use_cal_btn = ttk.Button(calibration_row, text="🎯 Use from Calibration Tab", command=self._use_calibration_module)
        use_cal_btn.pack(side=tk.LEFT)
        
        # Calibration status
        calibration_status_row = ttk.Frame(camera_frame)
        calibration_status_row.pack(fill=tk.X)
        
        ttk.Label(calibration_status_row, text="Status:").pack(side=tk.LEFT)
        self.calibration_status_label = ttk.Label(calibration_status_row, textvariable=self.calibration_status_var,
                                                 foreground="red")
        self.calibration_status_label.pack(side=tk.LEFT, padx=(10, 0))
        
        # Bind camera selection events
        self.left_camera_combo.bind('<<ComboboxSelected>>', self._on_camera_change)
        self.right_camera_combo.bind('<<ComboboxSelected>>', self._on_camera_change)
    
    def _create_algorithm_parameters_panel(self, parent: ttk.Frame) -> None:
        """Create algorithm parameters panel"""
        params_frame = ttk.LabelFrame(parent, text="⚙️ Algorithm Parameters", padding="10")
        params_frame.pack(fill=tk.X, pady=(0, 10))
        
        # Parameters grid
        params_grid = ttk.Frame(params_frame)
        params_grid.pack(fill=tk.X, pady=(0, 10))
        
        # Configure grid columns
        for i in range(6):
            params_grid.columnconfigure(i, weight=1)
        
        # Row 1: Basic parameters
        ttk.Label(params_grid, text="Block Size:").grid(row=0, column=0, sticky=tk.W, padx=(0, 5))
        block_size_spin = ttk.Spinbox(params_grid, from_=5, to=21, increment=2, 
                                     textvariable=self.block_size_var, width=8)
        block_size_spin.grid(row=0, column=1, sticky=tk.W, padx=(0, 15))
        
        ttk.Label(params_grid, text="Disparities:").grid(row=0, column=2, sticky=tk.W, padx=(0, 5))
        disp_spin = ttk.Spinbox(params_grid, from_=16, to=256, increment=16,
                               textvariable=self.num_disparities_var, width=8)
        disp_spin.grid(row=0, column=3, sticky=tk.W, padx=(0, 15))
        
        ttk.Label(params_grid, text="Min Disparity:").grid(row=0, column=4, sticky=tk.W, padx=(0, 5))
        min_disp_spin = ttk.Spinbox(params_grid, from_=0, to=64,
                                   textvariable=self.min_disparity_var, width=8)
        min_disp_spin.grid(row=0, column=5, sticky=tk.W)
        
        # Row 2: Advanced parameters (for SGBM)
        ttk.Label(params_grid, text="P1:").grid(row=1, column=0, sticky=tk.W, padx=(0, 5), pady=(10, 0))
        p1_spin = ttk.Spinbox(params_grid, from_=0, to=1000, textvariable=self.p1_var, width=8)
        p1_spin.grid(row=1, column=1, sticky=tk.W, padx=(0, 15), pady=(10, 0))
        
        ttk.Label(params_grid, text="P2:").grid(row=1, column=2, sticky=tk.W, padx=(0, 5), pady=(10, 0))
        p2_spin = ttk.Spinbox(params_grid, from_=0, to=1000, textvariable=self.p2_var, width=8)
        p2_spin.grid(row=1, column=3, sticky=tk.W, padx=(0, 15), pady=(10, 0))
        
        ttk.Label(params_grid, text="Uniqueness:").grid(row=1, column=4, sticky=tk.W, padx=(0, 5), pady=(10, 0))
        unique_spin = ttk.Spinbox(params_grid, from_=0, to=50, textvariable=self.uniqueness_ratio_var, width=8)
        unique_spin.grid(row=1, column=5, sticky=tk.W, pady=(10, 0))
        
        # Control buttons
        control_frame = ttk.Frame(params_frame)
        control_frame.pack(fill=tk.X)
        
        self.start_preview_btn = ttk.Button(control_frame, text="🎬 Start Preview", 
                                          command=self._start_preview)
        self.start_preview_btn.pack(side=tk.LEFT, padx=(0, 5))
        
        self.stop_preview_btn = ttk.Button(control_frame, text="⏹️ Stop Preview", 
                                         command=self._stop_preview, state="disabled")
        self.stop_preview_btn.pack(side=tk.LEFT, padx=(0, 5))
        
        self.compute_disparity_btn = ttk.Button(control_frame, text="📊 Compute Disparity", 
                                              command=self._compute_disparity, state="disabled")
        self.compute_disparity_btn.pack(side=tk.LEFT, padx=(0, 5))
        
        apply_params_btn = ttk.Button(control_frame, text="⚙️ Apply Parameters", 
                                     command=self._apply_parameters)
        apply_params_btn.pack(side=tk.LEFT)
        
        # Bind parameter changes
        for var in [self.block_size_var, self.num_disparities_var, self.min_disparity_var,
                   self.p1_var, self.p2_var, self.uniqueness_ratio_var]:
            var.trace('w', self._on_parameter_change)
    
    def _create_preview_panel(self, parent: ttk.Frame) -> None:
        """Create stereo preview and disparity visualization panel"""
        preview_frame = ttk.LabelFrame(parent, text="📺 Stereo Preview & Disparity Map", padding="10")
        preview_frame.pack(fill=tk.BOTH, expand=True, pady=(0, 10))
        
        # Video feeds container
        feeds_container = ttk.Frame(preview_frame, height=300)
        feeds_container.pack(fill=tk.X, pady=(0, 10))
        feeds_container.grid_propagate(False)
        
        # Configure grid
        feeds_container.columnconfigure(0, weight=1)
        feeds_container.columnconfigure(1, weight=1) 
        feeds_container.columnconfigure(2, weight=1)
        feeds_container.rowconfigure(0, weight=1)
        
        # Left camera feed
        left_frame = ttk.LabelFrame(feeds_container, text="Left Camera", padding="5")
        left_frame.grid(row=0, column=0, sticky=(tk.W, tk.E, tk.N, tk.S), padx=(0, 2))
        left_frame.columnconfigure(0, weight=1)
        left_frame.rowconfigure(0, weight=1)
        
        self.left_video_label = tk.Label(left_frame, 
                                   text="🔍 Load plugin & setup cameras\nLeft camera feed", 
                                   bg="black", fg="white", font=("Arial", 10),
                                   justify=tk.CENTER, width=30, height=12)
        self.left_video_label.grid(row=0, column=0, sticky=(tk.W, tk.E, tk.N, tk.S), padx=2, pady=2)
        
        # Right camera feed  
        right_frame = ttk.LabelFrame(feeds_container, text="Right Camera", padding="5")
        right_frame.grid(row=0, column=1, sticky=(tk.W, tk.E, tk.N, tk.S), padx=(2, 2))
        right_frame.columnconfigure(0, weight=1)
        right_frame.rowconfigure(0, weight=1)
        
        self.right_video_label = tk.Label(right_frame,
                                    text="🔍 Load plugin & setup cameras\nRight camera feed",
                                    bg="black", fg="white", font=("Arial", 10),
                                    justify=tk.CENTER, width=30, height=12)
        self.right_video_label.grid(row=0, column=0, sticky=(tk.W, tk.E, tk.N, tk.S), padx=2, pady=2)
        
        # Disparity map
        disparity_frame = ttk.LabelFrame(feeds_container, text="Disparity Map", padding="5")
        disparity_frame.grid(row=0, column=2, sticky=(tk.W, tk.E, tk.N, tk.S), padx=(2, 0))
        disparity_frame.columnconfigure(0, weight=1)
        disparity_frame.rowconfigure(0, weight=1)
        
        self.disparity_label = tk.Label(disparity_frame,
                                       text="📊 Compute disparity\nDisparity visualization",
                                       bg="black", fg="white", font=("Arial", 10),
                                       justify=tk.CENTER, width=30, height=12)
        self.disparity_label.grid(row=0, column=0, sticky=(tk.W, tk.E, tk.N, tk.S), padx=2, pady=2)
        
        # Visualization controls
        viz_controls = ttk.Frame(preview_frame)
        viz_controls.pack(fill=tk.X)
        
        ttk.Label(viz_controls, text="Colormap:").pack(side=tk.LEFT)
        colormap_combo = ttk.Combobox(viz_controls, textvariable=self.colormap_var,
                                     values=["JET", "HOT", "COOL", "RAINBOW", "VIRIDIS"], 
                                     width=10, state="readonly")
        colormap_combo.pack(side=tk.LEFT, padx=(5, 15))
        
        auto_range_check = ttk.Checkbutton(viz_controls, text="Auto Range", 
                                          variable=self.auto_range_var,
                                          command=self._on_auto_range_change)
        auto_range_check.pack(side=tk.LEFT, padx=(0, 15))
        
        ttk.Label(viz_controls, text="Range:").pack(side=tk.LEFT)
        self.min_range_spin = ttk.Spinbox(viz_controls, from_=0, to=255, 
                                         textvariable=self.min_range_var, width=6)
        self.min_range_spin.pack(side=tk.LEFT, padx=(5, 5))
        
        ttk.Label(viz_controls, text="to").pack(side=tk.LEFT)
        self.max_range_spin = ttk.Spinbox(viz_controls, from_=0, to=255,
                                         textvariable=self.max_range_var, width=6)
        self.max_range_spin.pack(side=tk.LEFT, padx=(5, 0))
    
    def _create_results_panel(self, parent: ttk.Frame) -> None:
        """Create results and export panel"""
        results_frame = ttk.LabelFrame(parent, text="📊 Results & Export", padding="10")
        results_frame.pack(fill=tk.X)
        
        # Statistics display
        stats_frame = ttk.Frame(results_frame)
        stats_frame.pack(fill=tk.X, pady=(0, 10))
        
        # Statistics grid
        stats_grid = ttk.Frame(stats_frame)
        stats_grid.pack(fill=tk.X)
        
        for i in range(4):
            stats_grid.columnconfigure(i, weight=1)
        
        # Processing time
        ttk.Label(stats_grid, text="Processing Time:", font=("Arial", 9)).grid(row=0, column=0, sticky=tk.W)
        ttk.Label(stats_grid, textvariable=self.processing_time_var, 
                 font=("Arial", 9, "bold"), foreground="blue").grid(row=1, column=0, sticky=tk.W)
        
        # Valid pixels
        ttk.Label(stats_grid, text="Valid Pixels:", font=("Arial", 9)).grid(row=0, column=1, sticky=tk.W)
        ttk.Label(stats_grid, textvariable=self.valid_pixels_var,
                 font=("Arial", 9, "bold"), foreground="green").grid(row=1, column=1, sticky=tk.W)
        
        # Depth range
        ttk.Label(stats_grid, text="Depth Range:", font=("Arial", 9)).grid(row=0, column=2, sticky=tk.W)
        ttk.Label(stats_grid, textvariable=self.depth_range_var,
                 font=("Arial", 9, "bold"), foreground="purple").grid(row=1, column=2, sticky=tk.W)
        
        # FPS
        ttk.Label(stats_grid, text="FPS:", font=("Arial", 9)).grid(row=0, column=3, sticky=tk.W)
        ttk.Label(stats_grid, textvariable=self.fps_var,
                 font=("Arial", 9, "bold"), foreground="orange").grid(row=1, column=3, sticky=tk.W)
        
        # Export buttons
        export_frame = ttk.Frame(results_frame)
        export_frame.pack(fill=tk.X)
        
        ttk.Button(export_frame, text="💾 Save Disparity Map", 
                  command=self._save_disparity).pack(side=tk.LEFT, padx=(0, 10))
        ttk.Button(export_frame, text="📋 Export Point Cloud", 
                  command=self._export_point_cloud).pack(side=tk.LEFT, padx=(0, 10))
        ttk.Button(export_frame, text="📄 Export Settings", 
                  command=self._export_settings).pack(side=tk.LEFT)
        
        # Status
        status_frame = ttk.Frame(results_frame)
        status_frame.pack(fill=tk.X, pady=(10, 0))
        
        ttk.Label(status_frame, text="Status:").pack(side=tk.LEFT)
        self.status_label = ttk.Label(status_frame, textvariable=self.status_var, foreground="blue")
        self.status_label.pack(side=tk.LEFT, padx=(10, 0))
    
    # Event handlers
    def _refresh_plugins(self):
        """Refresh available stereo vision plugins"""
        print("🔄 DEBUG: _refresh_plugins() called in StereoVisionView")
        if 'refresh_plugins' in self.callbacks:
            self.callbacks['refresh_plugins']()
        self.update_status("Refreshing plugins...")
    
    def _on_plugin_change(self, event):
        """Handle plugin selection change"""
        plugin_name = self.plugin_var.get()
        print(f"🔧 DEBUG: Plugin selected: {plugin_name}")
        if plugin_name:
            self.update_plugin_status("Plugin selected - click Load Plugin")
    
    def _load_selected_plugin(self):
        """Load the selected plugin"""
        plugin_name = self.plugin_var.get()
        print(f"📥 DEBUG: Loading plugin: {plugin_name}")
        
        if not plugin_name:
            messagebox.showerror("Error", "Please select a plugin first")
            return
        
        if 'load_plugin' in self.callbacks:
            success = self.callbacks['load_plugin'](plugin_name)
            if success:
                self.update_plugin_status(f"✅ {plugin_name} loaded", "green")
                self._update_ui_state()
            else:
                self.update_plugin_status("❌ Failed to load plugin", "red")
        else:
            messagebox.showerror("Error", "Plugin loading not available")
    
    def _detect_cameras(self):
        """Detect available cameras"""
        print("🔍 DEBUG: _detect_cameras() called in StereoVisionView")
        
        if 'detect_cameras' in self.callbacks:
            try:
                cameras = self.callbacks['detect_cameras']()
                print(f"📊 DEBUG: Available cameras: {cameras}")
                
                camera_names = [f"Camera {i}" for i in cameras]
                
                self.left_camera_combo['values'] = camera_names
                self.right_camera_combo['values'] = camera_names
                
                if len(camera_names) >= 2:
                    self.left_camera_combo.current(0)
                    self.right_camera_combo.current(1)
                    self.update_status("Cameras detected - Load calibration to continue")
                elif len(camera_names) == 1:
                    self.left_camera_combo.current(0)
                    # Don't set right camera if only one available
                    self.update_status("Only one camera detected - Need 2 cameras for stereo vision")
                else:
                    self.update_status("No cameras detected - Check permissions")
                self._update_ui_state()
                
            except Exception as e:
                print(f"❌ DEBUG: Error in camera detection: {e}")
                self.update_status("Error detecting cameras")
        else:
            self.update_status("Camera detection not available")
    
    def _load_calibration_file(self):
        """Load calibration from file"""
        filename = filedialog.askopenfilename(
            title="Load Stereo Calibration",
            filetypes=[("YAML files", "*.yaml"), ("JSON files", "*.json"), ("All files", "*.*")]
        )
        
        if filename and 'load_calibration_file' in self.callbacks:
            success = self.callbacks['load_calibration_file'](filename)
            if success:
                self.update_calibration_status("✅ Calibration loaded from file", "green")
                self._update_ui_state()
            else:
                self.update_calibration_status("❌ Failed to load calibration", "red")
    
    def _use_calibration_module(self):
        """Use calibration from calibration module"""
        if 'use_calibration_module' in self.callbacks:
            success = self.callbacks['use_calibration_module']()
            if success:
                self.update_calibration_status("✅ Using calibration from module", "green")
                self._update_ui_state()
            else:
                messagebox.showinfo("Info", "No calibration available from calibration module")
    
    def _on_camera_change(self, event):
        """Handle camera selection change"""
        self._update_ui_state()
    
    def _start_preview(self):
        """Start stereo preview"""
        left_camera = self.left_camera_var.get()
        right_camera = self.right_camera_var.get()
        
        if not left_camera or not right_camera:
            messagebox.showerror("Error", "Please select both cameras")
            return
        
        if left_camera == right_camera:
            messagebox.showerror("Error", "Left and right cameras must be different")
            return
        
        if 'start_stereo_preview' in self.callbacks:
            left_id = int(left_camera.split()[-1])
            right_id = int(right_camera.split()[-1])
            
            success = self.callbacks['start_stereo_preview'](left_id, right_id)
            
            if success:
                self.is_previewing = True
                self._start_preview_thread()
                self._update_ui_state()
                self.update_status("Stereo preview started")
            else:
                messagebox.showerror("Error", "Failed to start stereo preview")
    
    def _stop_preview(self):
        """Stop stereo preview"""
        self.is_previewing = False
        
        if 'stop_stereo_preview' in self.callbacks:
            self.callbacks['stop_stereo_preview']()
        
        # Clear displays
        self.left_video_label.config(image="", text="🔍 Setup cameras to restart\nLeft camera feed")
        self.right_video_label.config(image="", text="🔍 Setup cameras to restart\nRight camera feed")
        self.disparity_label.config(image="", text="📊 Compute disparity\nDisparity visualization")
        
        self._update_ui_state()
        self.update_status("Stereo preview stopped")
    
    def _compute_disparity(self):
        """Compute disparity map"""
        # Fix: Properly check numpy arrays
        if (self.current_left_frame is None or self.current_right_frame is None or 
            self.current_left_frame.size == 0 or self.current_right_frame.size == 0):
            messagebox.showerror("Error", "No stereo frames available")
            return
        
        if 'compute_disparity' in self.callbacks:
            self.is_processing = True
            self._update_ui_state()
            
            # Run disparity computation in background
            threading.Thread(target=self._compute_disparity_thread, daemon=True).start()
    
    def _compute_disparity_thread(self):
        """Compute disparity in background thread"""
        try:
            stereo_frames = (self.current_left_frame, self.current_right_frame)
            disparity_map = self.callbacks['compute_disparity'](stereo_frames)
            
            if disparity_map is not None:
                self.current_disparity = disparity_map
                # Update display in main thread
                self.disparity_label.after(0, lambda: self._update_disparity_display(disparity_map))
                
                # Update statistics
                if 'get_processing_stats' in self.callbacks:
                    stats = self.callbacks['get_processing_stats']()
                    self.disparity_label.after(0, lambda: self._update_statistics(stats))
            
        except Exception as e:
            print(f"❌ Disparity computation error: {e}")
        finally:
            self.disparity_label.after(0, lambda: setattr(self, 'is_processing', False))
            self.disparity_label.after(0, self._update_ui_state)
    
    def _apply_parameters(self):
        """Apply algorithm parameters"""
        if 'update_algorithm_parameters' in self.callbacks:
            params = {
                'block_size': self.block_size_var.get(),
                'num_disparities': self.num_disparities_var.get(),
                'min_disparity': self.min_disparity_var.get(),
                'p1': self.p1_var.get(),
                'p2': self.p2_var.get(),
                'uniqueness_ratio': self.uniqueness_ratio_var.get()
            }
            self.callbacks['update_algorithm_parameters'](params)
            self.update_status("Algorithm parameters updated")
    
    def _on_parameter_change(self, *args):
        """Handle parameter changes"""
        # Auto-apply parameters when changed
        if hasattr(self, '_param_update_timer'):
            self.parent_frame.after_cancel(self._param_update_timer)
        self._param_update_timer = self.parent_frame.after(1000, self._apply_parameters)
    
    def _on_auto_range_change(self):
        """Handle auto range toggle"""
        if self.auto_range_var.get():
            self.min_range_spin.config(state="disabled")
            self.max_range_spin.config(state="disabled")
        else:
            self.min_range_spin.config(state="normal")
            self.max_range_spin.config(state="normal")
    
    def _save_disparity(self):
        """Save current disparity map"""
        if self.current_disparity is None:
            messagebox.showerror("Error", "No disparity map to save")
            return
        
        filename = filedialog.asksaveasfilename(
            title="Save Disparity Map",
            defaultextension=".png",
            filetypes=[("PNG files", "*.png"), ("TIFF files", "*.tiff"), ("All files", "*.*")]
        )
        
        if filename and 'export_disparity_map' in self.callbacks:
            success = self.callbacks['export_disparity_map'](filename)
            if success:
                messagebox.showinfo("Success", f"Disparity map saved to {filename}")
            else:
                messagebox.showerror("Error", "Failed to save disparity map")
    
    def _export_point_cloud(self):
        """Export point cloud"""
        if self.current_disparity is None:
            messagebox.showerror("Error", "No disparity map to export")
            return
        
        filename = filedialog.asksaveasfilename(
            title="Export Point Cloud",
            defaultextension=".ply",
            filetypes=[("PLY files", "*.ply"), ("NumPy files", "*.npy"), ("All files", "*.*")]
        )
        
        if filename and 'export_point_cloud' in self.callbacks:
            success = self.callbacks['export_point_cloud'](filename)
            if success:
                messagebox.showinfo("Success", f"Point cloud exported to {filename}")
            else:
                messagebox.showerror("Error", "Failed to export point cloud")
    
    def _export_settings(self):
        """Export current settings"""
        filename = filedialog.asksaveasfilename(
            title="Export Settings",
            defaultextension=".yaml",
            filetypes=[("YAML files", "*.yaml"), ("JSON files", "*.json")]
        )
        
        if filename:
            import yaml
            settings = {
                'plugin': self.plugin_var.get(),
                'algorithm_parameters': {
                    'block_size': self.block_size_var.get(),
                    'num_disparities': self.num_disparities_var.get(),
                    'min_disparity': self.min_disparity_var.get(),
                    'p1': self.p1_var.get(),
                    'p2': self.p2_var.get(),
                    'uniqueness_ratio': self.uniqueness_ratio_var.get()
                },
                'visualization': {
                    'colormap': self.colormap_var.get(),
                    'auto_range': self.auto_range_var.get(),
                    'min_range': self.min_range_var.get(),
                    'max_range': self.max_range_var.get()
                }
            }
            
            try:
                with open(filename, 'w') as f:
                    yaml.dump(settings, f, default_flow_style=False)
                messagebox.showinfo("Success", f"Settings exported to {filename}")
            except Exception as e:
                messagebox.showerror("Error", f"Failed to export settings: {e}")
    
    # Helper methods
    def _start_preview_thread(self):
        """Start preview thread"""
        if self.preview_thread and self.preview_thread.is_alive():
            return
        
        self.preview_thread = threading.Thread(target=self._preview_loop, daemon=True)
        self.preview_thread.start()
    
    def _preview_loop(self):
        """Preview loop running in background thread"""
        while self.is_previewing:
            try:
                if 'get_camera_frames' in self.callbacks:
                    frames = self.callbacks['get_camera_frames']()
                    
                    if frames and len(frames) == 2:
                        left_frame, right_frame = frames
                        
                        # Fix: Properly store frames as numpy arrays
                        if left_frame is not None and right_frame is not None:
                            self.current_left_frame = left_frame.copy()  # Make copies
                            self.current_right_frame = right_frame.copy()
                            
                            # Update displays in main thread
                            self.left_video_label.after(0, lambda: self._update_stereo_display(left_frame, right_frame))
                    else:
                        print("⚠️ DEBUG: No valid frames received")
                
                time.sleep(1.0 / 30.0)  # 30 FPS
                
            except Exception as e:
                print(f"❌ Preview loop error: {e}")
                time.sleep(0.1)
    
    def _update_stereo_display(self, left_frame, right_frame):
        """Update stereo camera displays"""
        try:
            # Fix: Properly check if frames are valid
            if left_frame is None or right_frame is None:
                print("⚠️ DEBUG: One or both frames are None")
                return
                
            if left_frame.size == 0 or right_frame.size == 0:
                print("⚠️ DEBUG: One or both frames are empty")
                return
                
            print(f"🖼️ DEBUG: Updating video display - Left: {left_frame.shape}, Right: {right_frame.shape}")
            
            target_size = (320, 240)
            
            left_image = self._frame_to_photo(left_frame, target_size)
            right_image = self._frame_to_photo(right_frame, target_size)
            
            if left_image and right_image:  # Check if conversion succeeded
                self.left_video_label.config(image=left_image, text="")
                self.left_video_label.image = left_image
                
                self.right_video_label.config(image=right_image, text="")
                self.right_video_label.image = right_image
                
                print("✅ DEBUG: Video display updated successfully")
            else:
                print("❌ DEBUG: Failed to convert frames to images")
                
        except Exception as e:
            print(f"❌ DEBUG: Video display error: {e}")
            import traceback
            traceback.print_exc()
    
    def _update_disparity_display(self, disparity_map):
        """Update disparity map display with better visualization"""
        try:
            # Apply colormap
            colormap_name = self.colormap_var.get()
            colormap = getattr(cv2, f"COLORMAP_{colormap_name}", cv2.COLORMAP_JET)
            
            # Better normalization
            valid_disparities = disparity_map[disparity_map > 0]
            if len(valid_disparities) > 100:  # Need enough valid points
                if self.auto_range_var.get():
                    min_val = np.percentile(valid_disparities, 5)   # Use percentiles to ignore outliers
                    max_val = np.percentile(valid_disparities, 95)
                else:
                    min_val = self.min_range_var.get()
                    max_val = self.max_range_var.get()
                
                # Normalize to 0-255
                disparity_norm = np.zeros_like(disparity_map, dtype=np.uint8)
                valid_mask = disparity_map > 0
                disparity_norm[valid_mask] = np.clip(
                    (disparity_map[valid_mask] - min_val) / (max_val - min_val) * 255, 0, 255
                )
                
                # Apply colormap
                disparity_colored = cv2.applyColorMap(disparity_norm, colormap)
                disparity_rgb = cv2.cvtColor(disparity_colored, cv2.COLOR_BGR2RGB)
                
            else:
                # Not enough valid points - show in grayscale
                disparity_norm = np.clip(disparity_map * 4, 0, 255).astype(np.uint8)  # Scale up for visibility
                disparity_rgb = cv2.cvtColor(disparity_norm, cv2.COLOR_GRAY2RGB)
            
            # Convert to display format
            target_size = (320, 240)
            disparity_image = self._frame_to_photo(disparity_rgb, target_size)
            
            if disparity_image:
                self.disparity_label.config(image=disparity_image, text="")
                self.disparity_label.image = disparity_image
                
                # Update statistics
                valid_count = np.sum(disparity_map > 0)
                total_pixels = disparity_map.size
                valid_percent = (valid_count / total_pixels) * 100
                print(f"📊 Valid pixels: {valid_percent:.1f}% ({valid_count}/{total_pixels})")
            
        except Exception as e:
            print(f"❌ Disparity display error: {e}")
            import traceback
            traceback.print_exc()
    
    def _frame_to_photo(self, frame, target_size=None):
        """Convert numpy frame to PhotoImage"""
        try:
            if target_size is None:
                target_size = (320, 240)
            
            height, width = frame.shape[:2]
            target_width, target_height = target_size
            
            # Calculate aspect ratio preserving resize
            aspect = width / height
            if target_width / target_height > aspect:
                new_height = target_height
                new_width = int(target_height * aspect)
            else:
                new_width = target_width
                new_height = int(target_width / aspect)
            
            resized = cv2.resize(frame, (new_width, new_height))
            pil_image = Image.fromarray(resized)
            return ImageTk.PhotoImage(pil_image)
            
        except Exception as e:
            print(f"❌ Frame conversion error: {e}")
            return None
    
    def _update_statistics(self, stats):
        """Update processing statistics display"""
        self.processing_time_var.set(f"{stats.get('processing_time_ms', 0):.1f} ms")
        self.valid_pixels_var.set(f"{stats.get('valid_pixels_percent', 0):.1f}%")
        
        depth_range = stats.get('depth_range', (0, 0))
        self.depth_range_var.set(f"{depth_range[0]:.1f}-{depth_range[1]:.1f}")
        
        self.fps_var.set(f"{stats.get('fps', 0):.1f}")
    
    def _update_ui_state(self):
        """Update UI button states"""
        plugin_loaded = bool(self.plugin_var.get() and "✅" in self.plugin_status_var.get())
        calibration_loaded = "✅" in self.calibration_status_var.get()
        cameras_selected = bool(self.left_camera_var.get() and self.right_camera_var.get() 
                               and self.left_camera_var.get() != self.right_camera_var.get())
        
        # Preview buttons
        preview_ready = plugin_loaded and calibration_loaded and cameras_selected
        self.start_preview_btn.config(state="normal" if preview_ready and not self.is_previewing else "disabled")
        self.stop_preview_btn.config(state="normal" if self.is_previewing else "disabled")
        
        # Disparity button
        self.compute_disparity_btn.config(state="normal" if self.is_previewing and not self.is_processing else "disabled")
    
    # Public interface methods
    def update_plugin_list(self, plugins: List[str]) -> None:
        """Update available stereo vision plugins"""
        print(f"🔧 DEBUG: Updating plugin list: {plugins}")
        self.plugin_combo['values'] = plugins
        if plugins:
            self.plugin_combo.current(0)
            self.update_plugin_status("Plugins available - select and load one")
        else:
            self.update_plugin_status("No stereo vision plugins found", "red")
    
    def update_plugin_status(self, message: str, color: str = "orange") -> None:
        """Update plugin status message"""
        self.plugin_status_var.set(message)
        self.plugin_status_label.config(foreground=color)
    
    def update_calibration_status(self, message: str, color: str = "orange") -> None:
        """Update calibration status message"""
        self.calibration_status_var.set(message)
        self.calibration_status_label.config(foreground=color)
    
    def update_status(self, message: str) -> None:
        """Update main status message"""
        self.status_var.set(message)
    
    def cleanup(self) -> None:
        """Cleanup resources"""
        self.is_previewing = False
        if self.preview_thread and self.preview_thread.is_alive():
            self.preview_thread.join(timeout=1.0)