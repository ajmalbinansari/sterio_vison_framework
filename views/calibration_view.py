# views/calibration_view.py (FIXED - Added Plugin Selection)
"""
Enhanced Calibration View with Plugin Selection and Fixed Capture
"""
import tkinter as tk
from tkinter import ttk, messagebox, scrolledtext
from tkinter import filedialog
import cv2
import numpy as np
from PIL import Image, ImageTk
import threading
import time
from typing import Callable, Optional, Dict, Any, List, Tuple

class CalibrationView:
    """View for stereo camera calibration with plugin selection and dual camera feeds"""
    
    def __init__(self, parent_frame: ttk.Frame):
        self.parent_frame = parent_frame
        self.callbacks: Dict[str, Callable] = {}
        
        # Camera and calibration state
        self.left_camera = None
        self.right_camera = None
        self.is_previewing = False
        self.preview_thread = None
        self.current_left_frame = None
        self.current_right_frame = None
        
        # Debug counters
        self.debug_frame_count = 0
        self.debug_callback_count = 0
        self.debug_last_update = time.time()
        
        # UI components
        self.left_video_label: Optional[tk.Label] = None
        self.right_video_label: Optional[tk.Label] = None
        self.pattern_var = tk.StringVar(value="chessboard_9x6")
        self.min_depth_var = tk.IntVar(value=100)
        self.max_depth_var = tk.IntVar(value=2000)
        self.left_camera_var = tk.StringVar()
        self.right_camera_var = tk.StringVar()
        self.capture_count_var = tk.StringVar(value="0 / 20")
        self.status_var = tk.StringVar(value="Select plugin and cameras to start")
        
        # ✅ NEW: Plugin selection variables
        self.plugin_var = tk.StringVar()
        self.plugin_status_var = tk.StringVar(value="No plugin loaded")
        
        print("🎯 CalibrationView initializing...")
        self.setup_calibration_ui()
        print("✅ CalibrationView initialized")
    
    def register_callback(self, event: str, callback: Callable) -> None:
        """Register callback for calibration events"""
        self.callbacks[event] = callback
        print(f"📝 Registered calibration callback: {event}")
    
    def setup_calibration_ui(self) -> None:
        """Setup the calibration interface with scroll"""
        # Create a canvas with scrollbar
        canvas = tk.Canvas(self.parent_frame)
        scrollbar = ttk.Scrollbar(self.parent_frame, orient="vertical", command=canvas.yview)
        scrollable_frame = ttk.Frame(canvas)
        
        # Configure scrolling
        scrollable_frame.bind(
            "<Configure>",
            lambda e: canvas.configure(scrollregion=canvas.bbox("all"))
        )
        
        canvas.create_window((0, 0), window=scrollable_frame, anchor="nw")
        canvas.configure(yscrollcommand=scrollbar.set)
        
        # Pack canvas and scrollbar
        canvas.pack(side="left", fill="both", expand=True)
        scrollbar.pack(side="right", fill="y")
        
        def _configure_canvas(event):
            canvas.itemconfig(canvas.find_all()[0], width=event.width)
        canvas.bind('<Configure>', _configure_canvas)
        
        # Enable mouse wheel scrolling
        def _on_mousewheel(event):
            canvas.yview_scroll(int(-1*(event.delta/120)), "units")
        canvas.bind_all("<MouseWheel>", _on_mousewheel)
        
        # Now create the main content in scrollable_frame
        main_frame = ttk.Frame(scrollable_frame, padding="10")
        main_frame.pack(fill=tk.BOTH, expand=True)
        
        self._create_plugin_selection_panel(main_frame)
        self._create_camera_setup_panel(main_frame)
        self._create_controls_panel(main_frame)
        self._create_results_panel(main_frame)
    
    def _create_plugin_selection_panel(self, parent: ttk.Frame) -> None:
        """✅ NEW: Create plugin selection panel"""
        plugin_frame = ttk.LabelFrame(parent, text="🔧 Calibration Plugin", padding="10")
        plugin_frame.pack(fill=tk.X, pady=(0, 10))
        
        # Configure grid
        plugin_frame.columnconfigure(1, weight=1)
        
        # Plugin selection
        ttk.Label(plugin_frame, text="Plugin:").grid(row=0, column=0, sticky=tk.W, padx=(0, 10))
        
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
    
    def _create_camera_setup_panel(self, parent: ttk.Frame) -> None:
        """Create camera setup and preview panel"""
        camera_frame = ttk.LabelFrame(parent, text="📹 Stereo Camera Setup", padding="10")
        camera_frame.pack(fill=tk.X, pady=(0, 10))
        
        # Configure grid expansion
        camera_frame.columnconfigure(0, weight=1)
        camera_frame.columnconfigure(1, weight=1)
        
        # Camera selection panel
        selection_frame = ttk.Frame(camera_frame)
        selection_frame.grid(row=0, column=0, columnspan=2, sticky=(tk.W, tk.E), pady=(0, 10))
        selection_frame.columnconfigure(0, weight=1)
        selection_frame.columnconfigure(1, weight=1)
        
        # Left camera selection
        left_select_frame = ttk.Frame(selection_frame)
        left_select_frame.grid(row=0, column=0, sticky=(tk.W, tk.E), padx=(0, 5))
        
        ttk.Label(left_select_frame, text="Left Camera:").pack(anchor=tk.W)
        self.left_camera_combo = ttk.Combobox(left_select_frame, textvariable=self.left_camera_var, 
                                            width=20, state="readonly")
        self.left_camera_combo.pack(fill=tk.X, pady=(2, 0))
        
        # Right camera selection
        right_select_frame = ttk.Frame(selection_frame)
        right_select_frame.grid(row=0, column=1, sticky=(tk.W, tk.E), padx=(5, 0))
        
        ttk.Label(right_select_frame, text="Right Camera:").pack(anchor=tk.W)
        self.right_camera_combo = ttk.Combobox(right_select_frame, textvariable=self.right_camera_var,
                                            width=20, state="readonly")
        self.right_camera_combo.pack(fill=tk.X, pady=(2, 0))
        
        # Camera detection button
        detect_btn = ttk.Button(selection_frame, text="🔍 Detect Cameras", command=self._detect_cameras)
        detect_btn.grid(row=1, column=0, columnspan=2, pady=(10, 0))
        
        # Fixed height preview frame
        preview_frame = ttk.Frame(camera_frame, height=300)
        preview_frame.grid(row=1, column=0, columnspan=2, sticky=(tk.W, tk.E), pady=(10, 0))
        preview_frame.grid_propagate(False)
        
        # Configure preview_frame columns
        preview_frame.columnconfigure(0, weight=1)
        preview_frame.columnconfigure(1, weight=1)
        preview_frame.rowconfigure(0, weight=1)
        
        # Left camera feed frame
        left_feed_frame = ttk.LabelFrame(preview_frame, text="Left Camera", padding="5")
        left_feed_frame.grid(row=0, column=0, sticky=(tk.W, tk.E, tk.N, tk.S), padx=(0, 5))
        left_feed_frame.columnconfigure(0, weight=1)
        left_feed_frame.rowconfigure(0, weight=1)
        
        self.left_video_label = tk.Label(left_feed_frame, 
                                    text="🔍 Load plugin & detect cameras\nCamera feed will appear here", 
                                    bg="black", fg="white", font=("Arial", 12),
                                    justify=tk.CENTER, width=50, height=15)
        self.left_video_label.grid(row=0, column=0, sticky=(tk.W, tk.E, tk.N, tk.S), padx=5, pady=5)
        
        # Status below left video
        self.left_pattern_status = ttk.Label(left_feed_frame, text="🔴 No plugin loaded", 
                                        foreground="red")
        self.left_pattern_status.grid(row=1, column=0, pady=(5, 0))
        
        # Right camera feed frame
        right_feed_frame = ttk.LabelFrame(preview_frame, text="Right Camera", padding="5")
        right_feed_frame.grid(row=0, column=1, sticky=(tk.W, tk.E, tk.N, tk.S), padx=(5, 0))
        right_feed_frame.columnconfigure(0, weight=1)
        right_feed_frame.rowconfigure(0, weight=1)
        
        self.right_video_label = tk.Label(right_feed_frame,
                                        text="🔍 Load plugin & detect cameras\nCamera feed will appear here",
                                        bg="black", fg="white", font=("Arial", 12),
                                        justify=tk.CENTER, width=50, height=15)
        self.right_video_label.grid(row=0, column=0, sticky=(tk.W, tk.E, tk.N, tk.S), padx=5, pady=5)
        
        # Status below right video
        self.right_pattern_status = ttk.Label(right_feed_frame, text="🔴 No plugin loaded",
                                            foreground="red")
        self.right_pattern_status.grid(row=1, column=0, pady=(5, 0))
        
        # Bind camera selection events
        self.left_camera_combo.bind('<<ComboboxSelected>>', self._on_left_camera_change)
        self.right_camera_combo.bind('<<ComboboxSelected>>', self._on_right_camera_change)
    
    def _create_controls_panel(self, parent: ttk.Frame) -> None:
        """Create calibration controls panel"""
        controls_frame = ttk.LabelFrame(parent, text="🎯 Calibration Controls", padding="10")
        controls_frame.pack(fill=tk.X, pady=(0, 10))
        
        # Pattern and depth settings
        settings_frame = ttk.Frame(controls_frame)
        settings_frame.pack(fill=tk.X, pady=(0, 10))
        
        # Pattern selection
        pattern_frame = ttk.Frame(settings_frame)
        pattern_frame.pack(side=tk.LEFT, padx=(0, 20))
        
        ttk.Label(pattern_frame, text="Calibration Pattern:").pack(anchor=tk.W)
        pattern_combo = ttk.Combobox(pattern_frame, textvariable=self.pattern_var, 
                                   width=25, state="readonly")
        pattern_combo['values'] = [
            "chessboard_9x6 (8x5 corners)",
            "chessboard_8x5 (7x4 corners)", 
            "chessboard_7x5 (6x4 corners)",
            "circles_4x11"
        ]
        pattern_combo.pack(pady=(2, 0))
        
        # Depth range settings
        depth_frame = ttk.Frame(settings_frame)
        depth_frame.pack(side=tk.LEFT)
        
        ttk.Label(depth_frame, text="Working Depth Range (mm):").pack(anchor=tk.W)
        
        depth_inputs = ttk.Frame(depth_frame)
        depth_inputs.pack(pady=(2, 0))
        
        ttk.Label(depth_inputs, text="Min:").grid(row=0, column=0, padx=(0, 5))
        min_depth_spin = ttk.Spinbox(depth_inputs, from_=50, to=500, textvariable=self.min_depth_var, width=8)
        min_depth_spin.grid(row=0, column=1, padx=(0, 10))
        
        ttk.Label(depth_inputs, text="Max:").grid(row=0, column=2, padx=(0, 5))
        max_depth_spin = ttk.Spinbox(depth_inputs, from_=500, to=5000, textvariable=self.max_depth_var, width=8)
        max_depth_spin.grid(row=0, column=3)
        
        # Capture progress
        progress_frame = ttk.Frame(controls_frame)
        progress_frame.pack(fill=tk.X, pady=(0, 10))
        
        ttk.Label(progress_frame, text="Capture Progress:").pack(anchor=tk.W)
        
        progress_display = ttk.Frame(progress_frame)
        progress_display.pack(fill=tk.X, pady=(2, 0))
        
        self.progress_bar = ttk.Progressbar(progress_display, mode='determinate', maximum=20)
        self.progress_bar.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 10))
        
        ttk.Label(progress_display, textvariable=self.capture_count_var).pack(side=tk.LEFT)
        
        # Control buttons
        buttons_frame = ttk.Frame(controls_frame)
        buttons_frame.pack(fill=tk.X)
        
        self.start_preview_btn = ttk.Button(buttons_frame, text="📹 Start Preview", 
                                          command=self._start_preview)
        self.start_preview_btn.pack(side=tk.LEFT, padx=(0, 5))
        
        self.stop_preview_btn = ttk.Button(buttons_frame, text="⏹️ Stop Preview", 
                                         command=self._stop_preview, state="disabled")
        self.stop_preview_btn.pack(side=tk.LEFT, padx=(0, 5))
        
        self.capture_btn = ttk.Button(buttons_frame, text="📸 Capture Image Pair", 
                                    command=self._capture_image_pair, state="disabled")
        self.capture_btn.pack(side=tk.LEFT, padx=(0, 5))
        
        self.test_pattern_btn = ttk.Button(buttons_frame, text="🔍 Test Pattern", 
                                         command=self._test_pattern, state="disabled")
        self.test_pattern_btn.pack(side=tk.LEFT, padx=(0, 5))
        
        self.calibrate_btn = ttk.Button(buttons_frame, text="🎯 Start Calibration", 
                                      command=self._start_calibration, state="disabled")
        self.calibrate_btn.pack(side=tk.LEFT, padx=(0, 5))
        
        self.reset_btn = ttk.Button(buttons_frame, text="🔄 Reset", 
                                  command=self._reset_capture)
        self.reset_btn.pack(side=tk.LEFT)
        
        # Status display
        status_frame = ttk.Frame(controls_frame)
        status_frame.pack(fill=tk.X, pady=(10, 0))
        
        ttk.Label(status_frame, text="Status:").pack(side=tk.LEFT)
        self.status_label = ttk.Label(status_frame, textvariable=self.status_var, foreground="blue")
        self.status_label.pack(side=tk.LEFT, padx=(10, 0))
    
    def _create_results_panel(self, parent: ttk.Frame) -> None:
        """Create calibration results panel"""
        self.results_frame = ttk.LabelFrame(parent, text="🎯 Calibration Results", padding="10")
        # Initially hidden - will be shown after calibration
        
        # Create notebook for different result views
        self.results_notebook = ttk.Notebook(self.results_frame)
        self.results_notebook.pack(fill=tk.BOTH, expand=True)
        
        # Overview tab
        overview_frame = ttk.Frame(self.results_notebook, padding="10")
        self.results_notebook.add(overview_frame, text="📊 Overview")
        self._create_overview_tab(overview_frame)
        
        # Parameters tab
        params_frame = ttk.Frame(self.results_notebook, padding="10")
        self.results_notebook.add(params_frame, text="📋 Parameters")
        self._create_parameters_tab(params_frame)
        
        # Export controls
        export_frame = ttk.Frame(self.results_frame)
        export_frame.pack(fill=tk.X, pady=(10, 0))
        
        ttk.Button(export_frame, text="💾 Save Calibration", 
                  command=self._save_calibration).pack(side=tk.LEFT, padx=(0, 10))
        ttk.Button(export_frame, text="📋 Copy Parameters", 
                  command=self._copy_parameters).pack(side=tk.LEFT, padx=(0, 10))
        ttk.Button(export_frame, text="📄 Export Complete", 
                  command=self._export_complete).pack(side=tk.LEFT)
    
    def _create_overview_tab(self, parent: ttk.Frame) -> None:
        """Create overview results tab"""
        # Key metrics in a grid
        metrics_frame = ttk.LabelFrame(parent, text="Key Metrics", padding="10")
        metrics_frame.pack(fill=tk.X, pady=(0, 10))
        
        # Create metric boxes
        metrics_grid = ttk.Frame(metrics_frame)
        metrics_grid.pack(fill=tk.X)
        
        # Configure grid
        for i in range(4):
            metrics_grid.columnconfigure(i, weight=1)
        
        self.reprojection_error_var = tk.StringVar(value="--")
        self.baseline_distance_var = tk.StringVar(value="--")
        self.quality_score_var = tk.StringVar(value="--")
        self.images_used_var = tk.StringVar(value="--")
        
        # Metric 1: Reprojection Error
        metric1 = ttk.Frame(metrics_grid)
        metric1.grid(row=0, column=0, padx=5, pady=5, sticky=(tk.W, tk.E))
        ttk.Label(metric1, text="Reprojection Error", font=("Arial", 9)).pack()
        ttk.Label(metric1, textvariable=self.reprojection_error_var, 
                 font=("Arial", 12, "bold"), foreground="blue").pack()
        ttk.Label(metric1, text="pixels", font=("Arial", 8)).pack()
        
        # Metric 2: Baseline Distance
        metric2 = ttk.Frame(metrics_grid)
        metric2.grid(row=0, column=1, padx=5, pady=5, sticky=(tk.W, tk.E))
        ttk.Label(metric2, text="Baseline Distance", font=("Arial", 9)).pack()
        ttk.Label(metric2, textvariable=self.baseline_distance_var,
                 font=("Arial", 12, "bold"), foreground="green").pack()
        ttk.Label(metric2, text="mm", font=("Arial", 8)).pack()
        
        # Metric 3: Quality Score
        metric3 = ttk.Frame(metrics_grid)
        metric3.grid(row=0, column=2, padx=5, pady=5, sticky=(tk.W, tk.E))
        ttk.Label(metric3, text="Quality Score", font=("Arial", 9)).pack()
        self.quality_score_label = ttk.Label(metric3, textvariable=self.quality_score_var,
                                           font=("Arial", 12, "bold"))
        self.quality_score_label.pack()
        ttk.Label(metric3, text="0-1 scale", font=("Arial", 8)).pack()
        
        # Metric 4: Images Used
        metric4 = ttk.Frame(metrics_grid)
        metric4.grid(row=0, column=3, padx=5, pady=5, sticky=(tk.W, tk.E))
        ttk.Label(metric4, text="Images Used", font=("Arial", 9)).pack()
        ttk.Label(metric4, textvariable=self.images_used_var,
                 font=("Arial", 12, "bold"), foreground="purple").pack()
        ttk.Label(metric4, text="image pairs", font=("Arial", 8)).pack()
    
    def _create_parameters_tab(self, parent: ttk.Frame) -> None:
        """Create parameters results tab"""
        # Parameters display with scrollable text
        params_frame = ttk.LabelFrame(parent, text="Complete Parameters", padding="10")
        params_frame.pack(fill=tk.BOTH, expand=True)
        
        # Create text widget with scrollbar
        text_frame = ttk.Frame(params_frame)
        text_frame.pack(fill=tk.BOTH, expand=True)
        
        self.params_text = tk.Text(text_frame, wrap=tk.WORD, font=("Courier", 10))
        params_scrollbar = ttk.Scrollbar(text_frame, orient=tk.VERTICAL, command=self.params_text.yview)
        self.params_text.configure(yscrollcommand=params_scrollbar.set)
        
        self.params_text.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        params_scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        
        # Initially show placeholder text
        self.params_text.insert(tk.END, "Calibration parameters will appear here after calibration...")
    
    # ✅ NEW: Plugin event handlers
    def _refresh_plugins(self):
        """Refresh available calibration plugins"""
        print("🔄 DEBUG: _refresh_plugins() called in CalibrationView")
        if 'refresh_plugins' in self.callbacks:
            self.callbacks['refresh_plugins']()
        self.update_status("Refreshing plugins...")
    
    def _on_plugin_change(self, event):
        """Handle plugin selection change"""
        plugin_name = self.plugin_var.get()
        print(f"🔧 DEBUG: Plugin selected: {plugin_name}")
        if plugin_name:
            self.update_plugin_status("Plugin selected - click Load Plugin")
    
    def _save_calibration(self):
        """Save calibration results to file"""
        if 'save_calibration' in self.callbacks:
            filename = filedialog.asksaveasfilename(
                title="Save Calibration Results",
                defaultextension=".yaml",
                filetypes=[("YAML files", "*.yaml"), ("JSON files", "*.json")]
            )
            if filename:
                success = self.callbacks['save_calibration'](filename)  # Pass filename here
                if success:
                    messagebox.showinfo("Success", f"Calibration saved to {filename}")
                else:
                    messagebox.showerror("Error", "Failed to save calibration")

    def _copy_parameters(self):
        """Copy parameters to clipboard"""
        if 'get_calibration_summary' in self.callbacks:
            summary = self.callbacks['get_calibration_summary']()
            if summary:
                # Copy calibration parameters in Middlebury format
                middlebury_params = summary.get('middlebury_format', 'No calibration data')
                self.parent_frame.clipboard_clear()
                self.parent_frame.clipboard_append(middlebury_params)
                messagebox.showinfo("Copied", "Calibration parameters copied to clipboard")

    def _export_complete(self):
        """Export complete calibration data"""
        if 'export_complete_calibration' in self.callbacks:
            filename = filedialog.asksaveasfilename(
                title="Export Complete Calibration",
                defaultextension=".yaml", 
                filetypes=[("YAML files", "*.yaml")]
            )
            if filename:
                success = self.callbacks['export_complete_calibration'](filename)  # Pass filename here
                if success:
                    messagebox.showinfo("Success", f"Complete calibration exported to {filename}")
    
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
                
                # Update camera feed placeholders
                self.left_video_label.config(text="🔍 Detect cameras to start\nCamera feed will appear here")
                self.right_video_label.config(text="🔍 Detect cameras to start\nCamera feed will appear here")
                self.left_pattern_status.config(text="🟡 Plugin loaded", foreground="orange")
                self.right_pattern_status.config(text="🟡 Plugin loaded", foreground="orange")
                
                # ✅ NEW: Auto-start preview if cameras are already selected
                if self._can_auto_start_preview():
                    self.left_video_label.after(300, self._start_preview)
                    
            else:
                self.update_plugin_status("❌ Failed to load plugin", "red")
            self._update_ui_state()
        else:
            messagebox.showerror("Error", "Plugin loading not available")
        
    
    # Event handlers (existing ones remain the same)
    def _detect_cameras(self):
        """Detect available cameras with debugging"""
        print("🔍 DEBUG: _detect_cameras() called in CalibrationView")
        
        if 'detect_cameras' in self.callbacks:
            print("📞 DEBUG: Calling detect_cameras callback")
            cameras = self.callbacks['detect_cameras']()
            print(f"📊 DEBUG: Callback returned cameras: {cameras}")
            
            # Update dropdown lists
            camera_names = [f"Camera {i}" for i in cameras]
            print(f"🎛️ DEBUG: Setting camera names: {camera_names}")
            
            self.left_camera_combo['values'] = camera_names
            self.right_camera_combo['values'] = camera_names
            
            if len(camera_names) >= 2:
                self.left_camera_combo.current(0)
                self.right_camera_combo.current(1)
                self.update_status("Cameras detected - Starting preview...")
                print("✅ DEBUG: Set default camera selections")
                
                # ✅ NEW: Auto-start preview if plugin is loaded
                if self._can_auto_start_preview():
                    self.left_video_label.after(500, self._start_preview)  # Small delay
                    
            elif len(camera_names) == 1:
                self.left_camera_combo.current(0)
                self.update_status("Only one camera detected - Need 2 cameras for stereo calibration")
                print("⚠️ DEBUG: Only one camera available")
            else:
                self.update_status("No cameras detected - Check permissions")
                print("❌ DEBUG: No cameras detected")
            self._update_ui_state()
        else:
            print("❌ DEBUG: No detect_cameras callback registered!")
            self.update_status("ERROR: No camera detection callback")
    
    def _on_left_camera_change(self, event):
        """Handle left camera selection change"""
        camera_selection = self.left_camera_var.get()
        print(f"🎥 DEBUG: Left camera changed to: {camera_selection}")
        if camera_selection and 'left_camera_changed' in self.callbacks:
            camera_id = int(camera_selection.split()[-1])
            self.callbacks['left_camera_changed'](camera_id)
        
        # ✅ NEW: Auto-restart preview if currently running
        if self.is_previewing:
            self._restart_preview()
        # ✅ NEW: Auto-start if both cameras selected and plugin loaded
        elif self._can_auto_start_preview():
            self._start_preview()
        
        self._update_ui_state()
    
    def _on_right_camera_change(self, event):
        """Handle right camera selection change"""
        camera_selection = self.right_camera_var.get()
        print(f"🎥 DEBUG: Right camera changed to: {camera_selection}")
        if camera_selection and 'right_camera_changed' in self.callbacks:
            camera_id = int(camera_selection.split()[-1])
            self.callbacks['right_camera_changed'](camera_id)
        
        # ✅ NEW: Auto-restart preview if currently running
        if self.is_previewing:
            self._restart_preview()
        # ✅ NEW: Auto-start if both cameras selected and plugin loaded
        elif self._can_auto_start_preview():
            self._start_preview()
        
        self._update_ui_state()
    
    def _restart_preview(self):
        """Restart preview with new camera selection"""
        print("🔄 DEBUG: Restarting preview with new camera selection")
        self._stop_preview()
        # Small delay to ensure cleanup
        self.left_video_label.after(100, self._start_preview)

    def _can_auto_start_preview(self) -> bool:
        """Check if preview can be auto-started"""
        plugin_loaded = bool(self.plugin_var.get() and "✅" in self.plugin_status_var.get())
        both_cameras_selected = bool(self.left_camera_var.get() and self.right_camera_var.get() 
                                and self.left_camera_var.get() != self.right_camera_var.get())
        
        return plugin_loaded and both_cameras_selected and not self.is_previewing

    
    def _start_preview(self):
        """Start camera preview"""
        left_camera = self.left_camera_var.get()
        right_camera = self.right_camera_var.get()
        
        print(f"🎬 DEBUG: Starting preview - Left: {left_camera}, Right: {right_camera}")
        
        if not left_camera or not right_camera:
            messagebox.showerror("Error", "Please select both cameras")
            return
        
        if left_camera == right_camera:
            messagebox.showerror("Error", "Left and right cameras must be different")
            return
        
        if 'start_preview' in self.callbacks:
            left_id = int(left_camera.split()[-1])
            right_id = int(right_camera.split()[-1])
            print(f"📞 DEBUG: Calling start_preview callback with IDs: {left_id}, {right_id}")
            
            success = self.callbacks['start_preview'](left_id, right_id)
            print(f"📊 DEBUG: start_preview callback returned: {success}")
            
            if success:
                self.is_previewing = True
                self._start_preview_thread()
                self._update_ui_state()
                self.update_status("Camera preview started")
                print("✅ DEBUG: Preview started successfully")
            else:
                messagebox.showerror("Error", "Failed to start camera preview")
                print("❌ DEBUG: Preview failed to start")
        else:
            print("❌ DEBUG: No start_preview callback registered!")
            messagebox.showerror("Error", "Camera service not available")
    
    def _stop_preview(self):
        """Stop camera preview"""
        print("⏹️ DEBUG: Stopping preview")
        self.is_previewing = False
        
        if 'stop_preview' in self.callbacks:
            self.callbacks['stop_preview']()
            print("📞 DEBUG: Called stop_preview callback")
        
        # Clear video displays
        self.left_video_label.config(image="", text="🔍 Detect cameras to restart\nCamera feed will appear here")
        self.right_video_label.config(image="", text="🔍 Detect cameras to restart\nCamera feed will appear here")
        
        # Update status indicators
        self.left_pattern_status.config(text="🔴 Preview stopped", foreground="red")
        self.right_pattern_status.config(text="🔴 Preview stopped", foreground="red")
        
        self._update_ui_state()
        self.update_status("Camera preview stopped")
        print("✅ DEBUG: Preview stopped")
    
    def _capture_image_pair(self):
        """Capture calibration image pair with enhanced debugging"""
        print("📸 DEBUG: Capture image pair requested")
        print(f"📸 DEBUG: Current plugin: {self.plugin_var.get()}")
        print(f"📸 DEBUG: Previewing: {self.is_previewing}")
        
        if 'capture_image_pair' in self.callbacks:
            success = self.callbacks['capture_image_pair']()
            print(f"📸 DEBUG: Capture callback returned: {success}")
            
            if success:
                self._update_capture_progress()
                self.update_status("Image pair captured successfully")
                print("✅ DEBUG: Image pair captured")
            else:
                messagebox.showerror("Error", "Failed to capture image pair - check camera preview and plugin")
                print("❌ DEBUG: Image pair capture failed")
        else:
            print("❌ DEBUG: No capture_image_pair callback!")
            messagebox.showerror("Error", "Capture functionality not available")
    
    def _test_pattern(self):
        """Test pattern detection"""
        print("🔍 DEBUG: Test pattern requested")
        if 'test_pattern' in self.callbacks:
            result = self.callbacks['test_pattern']()
            print(f"📊 DEBUG: Pattern test result: {result}")
            
            # Show test results
            message = f"Pattern Detection Test Results:\n\n"
            message += f"Left Camera: {'✅ DETECTED' if result.get('left_detected') else '❌ NOT FOUND'}\n"
            message += f"Right Camera: {'✅ DETECTED' if result.get('right_detected') else '❌ NOT FOUND'}\n"
            message += f"\nPattern Points Expected: {result.get('pattern_points', 'N/A')}\n"
            message += f"Left Corners Found: {result.get('left_corners_count', 0)}\n"
            message += f"Right Corners Found: {result.get('right_corners_count', 0)}\n"
            
            if result.get('both_detected'):
                messagebox.showinfo("Pattern Test - Success", message + "\n🎯 Ready for calibration!")
            else:
                messagebox.showwarning("Pattern Test - Failed", message + "\n💡 Adjust lighting and pattern position.")
        else:
            print("❌ DEBUG: No test_pattern callback!")
    
    def _start_calibration(self):
        """Start calibration process"""
        print("🎯 DEBUG: Start calibration requested")
        if 'start_calibration' in self.callbacks:
            config = {
                'pattern': self._get_selected_pattern(),
                'min_working_depth': self.min_depth_var.get(),
                'max_working_depth': self.max_depth_var.get()
            }
            print(f"📊 DEBUG: Calibration config: {config}")
            
            success = self.callbacks['start_calibration'](config)
            if success:
                self.update_status("Calibration started...")
                self._update_ui_state()
                print("✅ DEBUG: Calibration started")
            else:
                messagebox.showerror("Error", "Failed to start calibration")
                print("❌ DEBUG: Calibration failed to start")
        else:
            print("❌ DEBUG: No start_calibration callback!")
    
    def _reset_capture(self):
        """Reset capture progress"""
        if messagebox.askyesno("Confirm Reset", "Clear all captured images and start over?"):
            if 'reset_capture' in self.callbacks:
                self.callbacks['reset_capture']()
            
            # Reset UI
            self.progress_bar['value'] = 0
            self.capture_count_var.set("0 / 20")
            self.results_frame.pack_forget()
            self._update_ui_state()
            self.update_status("Capture reset - ready to start over")
            print("🔄 DEBUG: Capture reset")
    

    
    # Helper methods (existing ones remain the same, plus new ones)
    def _start_preview_thread(self):
        """Start preview thread"""
        if self.preview_thread and self.preview_thread.is_alive():
            print("⚠️ DEBUG: Preview thread already running")
            return
        
        print("🧵 DEBUG: Starting preview thread")
        self.preview_thread = threading.Thread(target=self._preview_loop, daemon=True)
        self.preview_thread.start()
        print("✅ DEBUG: Preview thread started")
    
    def _preview_loop(self):
        """Preview loop running in background thread"""
        print("🎬 DEBUG: Preview loop started")
        self.debug_frame_count = 0
        self.debug_callback_count = 0
        self.debug_last_update = time.time()
        
        while self.is_previewing:
            try:
                self.debug_callback_count += 1
                
                # Get frames from camera service via callback
                if 'get_camera_frames' in self.callbacks:
                    frames = self.callbacks['get_camera_frames']()
                    
                    if frames and len(frames) == 2:
                        left_frame, right_frame = frames
                        self.debug_frame_count += 1
                        
                        # Debug info every 30 frames
                        if self.debug_frame_count % 30 == 0:
                            current_time = time.time()
                            elapsed = current_time - self.debug_last_update
                            fps = 30 / elapsed if elapsed > 0 else 0
                            print(f"📸 DEBUG: Frame {self.debug_frame_count}, FPS: {fps:.1f}")
                            self.debug_last_update = current_time
                        
                        # Update UI in main thread
                        self.left_video_label.after(0, lambda: self._update_video_display(left_frame, right_frame))
                    else:
                        # Debug no frames
                        if self.debug_callback_count % 60 == 0:  # Every 2 seconds
                            print(f"⚠️ DEBUG: No frames received (attempt {self.debug_callback_count})")
                else:
                    if self.debug_callback_count % 60 == 0:
                        print("❌ DEBUG: No get_camera_frames callback available")
                
                time.sleep(1.0 / 30.0)  # 30 FPS
                
            except Exception as e:
                print(f"❌ DEBUG: Preview loop error: {e}")
                import traceback
                traceback.print_exc()
                time.sleep(0.1)
        
        print("🏁 DEBUG: Preview loop ended")
    
    def _update_video_display(self, left_frame, right_frame):
        """Update video display with consistent sizing"""
        try:
            print(f"🖼️ DEBUG: Updating video display - Left: {left_frame.shape}, Right: {right_frame.shape}")
            
            # Use fixed size for both feeds (4:3 aspect ratio)
            target_size = (400, 300)
            
            # Convert frames to PhotoImage with consistent sizing
            left_image = self._frame_to_photo(left_frame, target_size)
            right_image = self._frame_to_photo(right_frame, target_size)
            
            # Update displays
            self.left_video_label.config(image=left_image, text="")
            self.left_video_label.image = left_image  # Keep reference
            
            self.right_video_label.config(image=right_image, text="")
            self.right_video_label.image = right_image  # Keep reference
            
            # Update status indicators
            self.left_pattern_status.config(text="🟢 Live preview", foreground="green")
            self.right_pattern_status.config(text="🟢 Live preview", foreground="green")
            
            print("✅ DEBUG: Video display updated successfully")
            
        except Exception as e:
            print(f"❌ DEBUG: Video display error: {e}")
            import traceback
            traceback.print_exc()
    
    def _frame_to_photo(self, frame, target_size=None):
        """Convert numpy frame to PhotoImage with consistent aspect ratio"""
        try:
            if target_size is None:
                target_size = (400, 300)  # Fixed 4:3 aspect ratio
            
            # Get original dimensions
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
            
            # Frame is already RGB from camera service, so resize directly
            resized = cv2.resize(frame, (new_width, new_height))
            
            # Convert to PIL Image (expects RGB)
            pil_image = Image.fromarray(resized)
            photo = ImageTk.PhotoImage(pil_image)
            
            return photo
            
        except Exception as e:
            print(f"❌ DEBUG: Frame conversion error: {e}")
            return None
    
    def _get_selected_pattern(self) -> Dict[str, Any]:
        """Get selected pattern configuration"""
        pattern_value = self.pattern_var.get()
        
        patterns = {
            'chessboard_9x6': {'type': 'chessboard', 'size': (8, 5), 'square_size': 25.0},
            'chessboard_8x5': {'type': 'chessboard', 'size': (7, 4), 'square_size': 25.0},
            'chessboard_7x5': {'type': 'chessboard', 'size': (6, 4), 'square_size': 30.0},
            'circles_4x11': {'type': 'circles', 'size': (4, 11), 'square_size': 20.0}
        }
        
        return patterns.get(pattern_value.split()[0], patterns['chessboard_9x6'])
    
    def _update_capture_progress(self):
        """Update capture progress display"""
        if 'get_capture_count' in self.callbacks:
            count = self.callbacks['get_capture_count']()
            self.progress_bar['value'] = count
            self.capture_count_var.set(f"{count} / 20")
            
            if count >= 10:
                self.calibrate_btn.config(state="normal")
            else:
                self.calibrate_btn.config(state="disabled")
    
    def _update_ui_state(self):
        """✅ ENHANCED: Update UI button states"""
        plugin_loaded = bool(self.plugin_var.get() and "✅" in self.plugin_status_var.get())
        both_cameras_selected = bool(self.left_camera_var.get() and self.right_camera_var.get() 
                                   and self.left_camera_var.get() != self.right_camera_var.get())
        
        print(f"🎛️ DEBUG: UI state - plugin loaded: {plugin_loaded}, cameras selected: {both_cameras_selected}, previewing: {self.is_previewing}")
        
        # Preview buttons
        preview_ready = plugin_loaded and both_cameras_selected
        self.start_preview_btn.config(state="normal" if preview_ready and not self.is_previewing else "disabled")
        self.stop_preview_btn.config(state="normal" if self.is_previewing else "disabled")
        
        # Capture and test buttons
        self.capture_btn.config(state="normal" if self.is_previewing else "disabled")
        self.test_pattern_btn.config(state="normal" if self.is_previewing else "disabled")
        
        # Update status if plugin not loaded
        if not plugin_loaded:
            self.update_status("Load a calibration plugin first")
        elif not both_cameras_selected:
            self.update_status("Select left and right cameras")
    
    # ✅ NEW: Public interface methods for plugin management
    def update_plugin_list(self, plugins: List[str]) -> None:
        """Update available calibration plugins"""
        print(f"🔧 DEBUG: CalibrationView.update_plugin_list() called with: {plugins}")
        
        if not hasattr(self, 'plugin_combo'):
            print("❌ DEBUG: plugin_combo not found!")
            return
            
        self.plugin_combo['values'] = plugins
        print(f"🔧 DEBUG: Set combo values to: {plugins}")
        
        if plugins:
            self.plugin_combo.current(0)
            print(f"🔧 DEBUG: Set current selection to first plugin: {plugins[0]}")
            self.update_plugin_status("Plugins available - select and load one")
        else:
            print("⚠️ DEBUG: No plugins to set")
            self.update_plugin_status("No calibration plugins found", "red")
    
    def update_plugin_status(self, message: str, color: str = "orange") -> None:
        """Update plugin status message"""
        self.plugin_status_var.set(message)
        self.plugin_status_label.config(foreground=color)
        print(f"🔧 DEBUG: Plugin status: {message}")
    
    # Public interface methods (existing ones remain the same)
    def update_status(self, message: str) -> None:
        """Update status message"""
        self.status_var.set(message)
        print(f"📋 DEBUG: Status updated: {message}")
    
    def show_calibration_results(self, results: Dict[str, Any]) -> None:
        """Show calibration results"""
        print(f"📊 DEBUG: Showing calibration results: {results}")
        
        # Update overview metrics
        reprojection = results.get('reprojection_error_pixels', results.get('reprojection_error', 0))
        baseline = results.get('baseline_distance_mm', results.get('baseline_distance', 0))
        images_used = results.get('num_images_used', results.get('images_used', 0))

        self.reprojection_error_var.set(f"{reprojection:.3f}")
        self.baseline_distance_var.set(f"{baseline:.1f}")
        
        
        
        
        self.images_used_var.set(str(images_used))
        
        quality_score = results.get('quality_score', 0)
        self.quality_score_var.set(f"{quality_score:.3f}")
        
        # Color code quality score
        if quality_score >= 0.8:
            self.quality_score_label.config(foreground="green")
        elif quality_score >= 0.6:
            self.quality_score_label.config(foreground="orange")
        else:
            self.quality_score_label.config(foreground="red")
        
        # Update parameters display
        params_text = self._format_calibration_parameters(results)
        self.params_text.delete(1.0, tk.END)
        self.params_text.insert(1.0, params_text)
        
        # Show results panel
        self.results_frame.pack(fill=tk.BOTH, expand=True, pady=(10, 0))
        
        self.update_status("Calibration completed successfully!")
    
    def _format_calibration_parameters(self, results: Dict[str, Any]) -> str:
        """Format calibration parameters for display"""
        print(results)
        text = "=== Enhanced Calibration Results ===\n\n"
        
        # Quality metrics
        text += "📊 QUALITY METRICS:\n"
        reprojection = results.get('reprojection_error_pixels', results.get('reprojection_error', 0))
        baseline = results.get('baseline_distance_mm', results.get('baseline_distance', 0))
        text += f"  Reprojection Error: {reprojection:.4f} pixels\n"
        text += f"  Baseline Distance: {baseline:.1f} mm\n"
        text += f"  Quality Score: {results.get('quality_score', 0):.3f}\n"

        
        # Camera parameters
        if 'camera_parameters' in results:
            cam_params = results['camera_parameters']
            text += "📷 CAMERA PARAMETERS:\n"
            text += f"  Focal Length: fx={cam_params.get('fx', 0):.1f}, fy={cam_params.get('fy', 0):.1f}\n"
            text += f"  Principal Point: cx={cam_params.get('cx', 0):.1f}, cy={cam_params.get('cy', 0):.1f}\n"
            text += f"  Image Size: {cam_params.get('width', 0)}x{cam_params.get('height', 0)}\n\n"
        
        # Add more parameter formatting as needed...
        return text
    
    def cleanup(self) -> None:
        """Cleanup resources"""
        print("🧹 DEBUG: CalibrationView cleanup")
        self.is_previewing = False
        if self.preview_thread and self.preview_thread.is_alive():
            self.preview_thread.join(timeout=1.0)
        print("✅ DEBUG: CalibrationView cleanup complete")