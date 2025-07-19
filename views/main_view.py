# views/main_view.py (FIXED - Enhanced Calibration Integration)
"""
Enhanced main view with proper calibration callback registration
"""
import tkinter as tk
from tkinter import ttk, messagebox, filedialog
from typing import Callable, Optional, Dict, Any, List
from abc import ABC, abstractmethod

from views.stereo_vision_view import StereoVisionView
from .plugin_view import PluginView
from .object_detection_view import ObjectDetectionView
from .calibration_view import CalibrationView
from .combined_detection_stereo_view import CombinedDetectionStereoView

class IMainView(ABC):
    """Interface for main view"""
    
    @abstractmethod
    def setup_ui(self) -> None:
        pass
    
    @abstractmethod
    def update_status(self, message: str) -> None:
        pass

class MainView(IMainView):
    """Enhanced main view with plugin management, object detection, and calibration"""
    
    def __init__(self, root: tk.Tk):
        self.root = root
        self.callbacks: Dict[str, Callable] = {}
        
        # UI components
        self.text_area: Optional[tk.Text] = None
        self.status_label: Optional[ttk.Label] = None
        self.progress_bar: Optional[ttk.Progressbar] = None
        self.notebook: Optional[ttk.Notebook] = None
        self.plugin_view: Optional[PluginView] = None
        self.detection_view: Optional[ObjectDetectionView] = None
        self.calibration_view: Optional[CalibrationView] = None
        self.stereo_vision_view: Optional[StereoVisionView] = None
        self.combined_view: Optional[CombinedDetectionStereoView] = None
    
    def register_callback(self, event: str, callback: Callable) -> None:
        """Register callback for UI events"""
        self.callbacks[event] = callback
    
    def setup_ui(self) -> None:
        """Setup the complete user interface"""
        self._setup_window()
        self._create_menu()
        self._create_main_interface()
        self._create_status_bar()
        self._bind_shortcuts()
    
    def _setup_window(self) -> None:
        """Configure the main window"""
        self.root.title("Modular Computer Vision Framework")
        self.root.geometry("1200x800")
        self.root.minsize(1000, 700)
        self._center_window()
        self.root.protocol("WM_DELETE_WINDOW", self._on_closing)
    
    def _center_window(self) -> None:
        """Center the window on the screen"""
        self.root.update_idletasks()
        width = self.root.winfo_width()
        height = self.root.winfo_height()
        x = (self.root.winfo_screenwidth() // 2) - (width // 2)
        y = (self.root.winfo_screenheight() // 2) - (height // 2)
        self.root.geometry(f"{width}x{height}+{x}+{y}")
    
    def _create_menu(self) -> None:
        """Create the menu bar"""
        menubar = tk.Menu(self.root)
        self.root.config(menu=menubar)
        
        # File menu
        file_menu = tk.Menu(menubar, tearoff=0)
        menubar.add_cascade(label="File", menu=file_menu)
        file_menu.add_command(label="New", command=self._trigger_callback('file_new'))
        file_menu.add_command(label="Open", command=self._trigger_callback('file_open'))
        file_menu.add_command(label="Save", command=self._trigger_callback('file_save'))
        file_menu.add_separator()
        file_menu.add_command(label="Exit", command=self._on_closing)
        
        # Calibration menu
        calibration_menu = tk.Menu(menubar, tearoff=0)
        menubar.add_cascade(label="Calibration", menu=calibration_menu)
        calibration_menu.add_command(label="Stereo Calibration", command=self._trigger_callback('show_calibration'))
        calibration_menu.add_separator()
        calibration_menu.add_command(label="Camera Manager", command=self._trigger_callback('show_camera_manager'))
        
        # Object Detection menu
        detection_menu = tk.Menu(menubar, tearoff=0)
        menubar.add_cascade(label="Object Detection", menu=detection_menu)
        detection_menu.add_command(label="Live Detection", command=self._trigger_callback('show_object_detection'))
        detection_menu.add_separator()
        detection_menu.add_command(label="Detection Settings", command=self._trigger_callback('detection_settings'))
        
        stereo_menu = tk.Menu(menubar, tearoff=0)
        menubar.add_cascade(label="Stereo Vision", menu=stereo_menu)
        stereo_menu.add_command(label="Disparity Mapping", command=self._trigger_callback('show_stereo_vision'))
        stereo_menu.add_separator()
        stereo_menu.add_command(label="Stereo Settings", command=self._trigger_callback('stereo_settings'))
        
        combined_menu = tk.Menu(menubar, tearoff=0)
        menubar.add_cascade(label="Combined Detection+Stereo", menu=combined_menu)
        combined_menu.add_command(label="Regional Depth Analysis", command=self._trigger_callback('show_combined_detection_stereo'))
        combined_menu.add_separator()
        combined_menu.add_command(label="Combined Settings", command=self._trigger_callback('combined_settings'))
        
        # Plugins menu
        plugins_menu = tk.Menu(menubar, tearoff=0)
        menubar.add_cascade(label="Plugins", menu=plugins_menu)
        plugins_menu.add_command(label="Refresh Plugins", command=self._trigger_callback('refresh_plugins'))
        plugins_menu.add_command(label="Plugin Manager", command=self._trigger_callback('show_plugin_manager'))
        plugins_menu.add_separator()
        plugins_menu.add_command(label="Plugin Settings", command=self._trigger_callback('plugin_settings'))
        
        # Help menu
        help_menu = tk.Menu(menubar, tearoff=0)
        menubar.add_cascade(label="Help", menu=help_menu)
        help_menu.add_command(label="About", command=self._trigger_callback('show_about'))
    
    def _create_main_interface(self) -> None:
        """Create the main application interface"""
        main_frame = ttk.Frame(self.root, padding="10")
        main_frame.grid(row=0, column=0, sticky=(tk.W, tk.E, tk.N, tk.S))
        
        self.root.columnconfigure(0, weight=1)
        self.root.rowconfigure(0, weight=1)
        main_frame.columnconfigure(0, weight=1)
        main_frame.rowconfigure(1, weight=1)
        
        # Toolbar
        self._create_toolbar(main_frame)
        
        # Main content with tabs
        self.notebook = ttk.Notebook(main_frame)
        self.notebook.grid(row=1, column=0, sticky=(tk.W, tk.E, tk.N, tk.S), pady=(10, 0))
        
        # Editor tab
        editor_frame = ttk.Frame(self.notebook)
        self.notebook.add(editor_frame, text="Editor")
        self._create_editor_content(editor_frame)
        
        # ✅ ENHANCED: Calibration tab (moved before detection for better workflow)
        calibration_frame = ttk.Frame(self.notebook)
        self.notebook.add(calibration_frame, text="Calibration")
        self.calibration_view = CalibrationView(calibration_frame)
        print("✅ CalibrationView created in main_view")
        
        # Object Detection tab
        detection_frame = ttk.Frame(self.notebook)
        self.notebook.add(detection_frame, text="Object Detection")
        self.detection_view = ObjectDetectionView(detection_frame)
        print("✅ ObjectDetectionView created in main_view")
        
        stereo_frame = ttk.Frame(self.notebook)
        self.notebook.add(stereo_frame, text="Stereo Vision")
        self.stereo_vision_view = StereoVisionView(stereo_frame)
        
        combined_frame = ttk.Frame(self.notebook)
        self.notebook.add(combined_frame, text="Detection + Stereo")
        self.combined_view = CombinedDetectionStereoView(combined_frame)
        print("✅ CombinedDetectionStereoView created in main_view")
        
        # Plugin management tab
        plugin_frame = ttk.Frame(self.notebook)
        self.notebook.add(plugin_frame, text="Plugin Manager")
        self.plugin_view = PluginView(plugin_frame)
        print("✅ PluginView created in main_view")
        
        # Note: Callbacks will be registered by the controller after view creation
        print("✅ All view components created, ready for callback registration")
    
    def _create_toolbar(self, parent: ttk.Frame) -> None:
        """Create toolbar"""
        toolbar_frame = ttk.Frame(parent)
        toolbar_frame.grid(row=0, column=0, sticky=(tk.W, tk.E))
        
        ttk.Button(toolbar_frame, text="New", command=self._trigger_callback('file_new')).pack(side=tk.LEFT, padx=(0, 5))
        ttk.Button(toolbar_frame, text="Open", command=self._trigger_callback('file_open')).pack(side=tk.LEFT, padx=(0, 5))
        ttk.Button(toolbar_frame, text="Save", command=self._trigger_callback('file_save')).pack(side=tk.LEFT, padx=(0, 5))
        
        ttk.Separator(toolbar_frame, orient=tk.VERTICAL).pack(side=tk.LEFT, fill=tk.Y, padx=10)
        
        ttk.Button(toolbar_frame, text="Calibration", command=self._trigger_callback('show_calibration')).pack(side=tk.LEFT, padx=(0, 5))
        ttk.Button(toolbar_frame, text="Object Detection", command=self._trigger_callback('show_object_detection')).pack(side=tk.LEFT, padx=(0, 5))
        ttk.Button(toolbar_frame, text="Stereo Vision", command=self._trigger_callback('show_stereo_vision')).pack(side=tk.LEFT, padx=(0, 5))
        ttk.Button(toolbar_frame, text="Refresh Plugins", command=self._trigger_callback('refresh_plugins')).pack(side=tk.LEFT, padx=(0, 5))
        ttk.Button(toolbar_frame, text="Settings", command=self._trigger_callback('show_settings')).pack(side=tk.LEFT)
    
    def _create_editor_content(self, parent: ttk.Frame) -> None:
        """Create editor content area"""
        parent.columnconfigure(0, weight=1)
        parent.rowconfigure(0, weight=1)
        
        # Text area with scrollbar
        self.text_area = tk.Text(parent, wrap=tk.WORD)
        scrollbar = ttk.Scrollbar(parent, orient=tk.VERTICAL, command=self.text_area.yview)
        self.text_area.configure(yscrollcommand=scrollbar.set)
        
        self.text_area.grid(row=0, column=0, sticky=(tk.W, tk.E, tk.N, tk.S))
        scrollbar.grid(row=0, column=1, sticky=(tk.N, tk.S))
        
        # Bind content change events
        self.text_area.bind('<KeyRelease>', self._on_content_changed)
        
    def show_stereo_vision_tab(self) -> None:
        """Switch to stereo vision tab"""
        if self.notebook:
            self.notebook.select(2)  # Stereo vision tab is index 2 (after calibration)
    
    def show_combined_tab(self) -> None:
        """Show the combined detection + stereo tab"""
        if self.notebook and self.combined_view:
            # Find the combined tab and select it
            for i in range(self.notebook.index("end")):
                if self.notebook.tab(i, "text") == "Detection + Stereo":
                    self.notebook.select(i)
                    break
            print("✅ Combined detection + stereo tab activated")
        else:
            print("❌ Combined view not available")
    
    def register_combined_callbacks(self, callbacks: Dict[str, Callable]) -> None:
        """Register combined detection + stereo callbacks"""
        if self.combined_view:
            print(f"📝 Registering {len(callbacks)} combined callbacks...")
            for event, callback in callbacks.items():
                self.combined_view.register_callback(event, callback)
                print(f"   ✅ {event}")
            print("✅ All combined callbacks registered successfully")
        else:
            print("❌ No combined view available for callback registration")

    def register_stereo_callbacks(self, callbacks: Dict[str, Callable]) -> None:
        """Register stereo vision callbacks with the stereo vision view"""
        if self.stereo_vision_view:
            for event, callback in callbacks.items():
                self.stereo_vision_view.register_callback(event, callback)
    
    def _create_status_bar(self) -> None:
        """Create status bar"""
        status_bar = ttk.Frame(self.root)
        status_bar.grid(row=1, column=0, sticky=(tk.W, tk.E))
        
        self.status_label = ttk.Label(status_bar, text="Ready")
        self.status_label.pack(side=tk.LEFT, padx=5)
        
        self.progress_bar = ttk.Progressbar(status_bar, mode='indeterminate')
    
    def _bind_shortcuts(self) -> None:
        """Bind keyboard shortcuts"""
        shortcuts = {
            '<Control-n>': 'file_new',
            '<Control-o>': 'file_open',
            '<Control-s>': 'file_save',
            '<F5>': 'refresh_plugins',
            '<Control-c>': 'show_calibration',
            '<Control-d>': 'show_object_detection'
        }
        
        for shortcut, callback_name in shortcuts.items():
            self.root.bind(shortcut, lambda e, cb=callback_name: self._trigger_callback(cb)())
    
    # ============================================================================
    # CALIBRATION METHODS - ENHANCED
    # ============================================================================
    
    def show_calibration_tab(self) -> None:
        """Switch to calibration tab"""
        if self.notebook:
            self.notebook.select(1)  # Calibration tab is index 1 (after editor)
            print("✅ Switched to calibration tab")
    
    def update_calibration_status(self, message: str) -> None:
        """Update calibration status"""
        if self.calibration_view:
            self.calibration_view.update_status(message)
            print(f"🎯 Calibration status: {message}")
        else:
            print(f"⚠️ No calibration view to update status: {message}")
    
    def show_calibration_results(self, results: Dict[str, Any]) -> None:
        """Show calibration results"""
        if self.calibration_view:
            self.calibration_view.show_calibration_results(results)
            print("✅ Calibration results displayed")
        else:
            print("⚠️ No calibration view to show results")
    
    def update_calibration_plugins(self, plugins: List[str]) -> None:
        """✅ NEW: Update available calibration plugins"""
        if self.calibration_view:
            self.calibration_view.update_plugin_list(plugins)
            print(f"✅ Updated calibration plugins: {plugins}")
        else:
            print(f"⚠️ No calibration view to update plugins: {plugins}")
    
    # ============================================================================
    # OBJECT DETECTION METHODS - EXISTING
    # ============================================================================
    
    def show_object_detection_tab(self) -> None:
        """Switch to object detection tab"""
        if self.notebook:
            self.notebook.select(2)  # Detection tab is index 2 (after calibration)
    
    def update_detection_plugins(self, plugins: list) -> None:
        """Update available detection plugins"""
        if self.detection_view:
            self.detection_view.update_plugin_list(plugins)
    
    def get_detection_settings(self) -> Dict[str, Any]:
        """Get current detection settings"""
        if self.detection_view:
            return self.detection_view.get_detection_settings()
        return {}
    
    # ============================================================================
    # PLUGIN METHODS - EXISTING
    # ============================================================================
    
    def update_plugin_display(self, plugins_data: Dict[str, Any]) -> None:
        """Update plugin display with new data"""
        if self.plugin_view:
            self.plugin_view.update_plugin_tree(plugins_data)
    
    def show_plugin_tab(self) -> None:
        """Switch to plugin management tab"""
        if self.notebook:
            self.notebook.select(3)  # Plugin tab is index 3 (after detection)
    
    # ============================================================================
    # EXISTING METHODS - UNCHANGED
    # ============================================================================
    
    def update_status(self, message: str) -> None:
        """Update status bar message"""
        if self.status_label:
            self.status_label.config(text=message)
        if self.detection_view:
            self.detection_view.update_status(message)
    
    def get_content(self) -> str:
        """Get content from text area"""
        if self.text_area:
            return self.text_area.get(1.0, tk.END)
        return ""
    
    def set_content(self, content: str) -> None:
        """Set content in text area"""
        if self.text_area:
            self.text_area.delete(1.0, tk.END)
            self.text_area.insert(1.0, content)
    
    def show_error(self, title: str, message: str) -> None:
        """Show error dialog"""
        messagebox.showerror(title, message)
    
    def show_info(self, title: str, message: str) -> None:
        """Show info dialog"""
        messagebox.showinfo(title, message)
    
    def ask_open_filename(self, title: str = "Open File") -> Optional[str]:
        """Show open file dialog"""
        return filedialog.askopenfilename(title=title)
    
    def ask_save_filename(self, title: str = "Save File") -> Optional[str]:
        """Show save file dialog"""
        return filedialog.asksaveasfilename(title=title)
    
    def _trigger_callback(self, event: str) -> Callable:
        """Create function that triggers registered callback"""
        def trigger():
            if event in self.callbacks:
                self.callbacks[event]()
        return trigger
    
    def _on_content_changed(self, event=None) -> None:
        """Handle content change events"""
        if 'content_changed' in self.callbacks:
            self.callbacks['content_changed']()
    
    def _on_closing(self) -> None:
        """Handle window closing"""
        # Cleanup calibration view
        if self.calibration_view:
            self.calibration_view.cleanup()
            
        if self.stereo_vision_view:
            self.stereo_vision_view.cleanup()
        
        # Cleanup detection view
        if self.detection_view:
            self.detection_view.cleanup()
        
        if 'window_closing' in self.callbacks:
            self.callbacks['window_closing']()
    
    # ============================================================================
    # CALLBACK REGISTRATION METHODS - ENHANCED
    # ============================================================================
    
    def register_calibration_callbacks(self, callbacks: Dict[str, Callable]) -> None:
        """✅ ENHANCED: Register calibration callbacks with the calibration view"""
        if self.calibration_view:
            print(f"📝 Registering {len(callbacks)} calibration callbacks...")
            for event, callback in callbacks.items():
                self.calibration_view.register_callback(event, callback)
                print(f"   ✅ {event}")
            print("✅ All calibration callbacks registered successfully")
        else:
            print("❌ No calibration view available for callback registration")
    
    def register_detection_callbacks(self, callbacks: Dict[str, Callable]) -> None:
        """Register detection callbacks with the detection view"""
        if self.detection_view:
            print(f"📝 Registering {len(callbacks)} detection callbacks...")
            for event, callback in callbacks.items():
                # Handle special cases that need direct assignment
                if event == 'detect_frame':
                    self.detection_view.register_callback(event, callback)
                elif event == 'plugin_selected':
                    self.detection_view.register_callback(event, callback)
                elif event == 'detection_started':
                    self.detection_view.register_callback(event, callback)
                elif event == 'detection_stopped':
                    self.detection_view.register_callback(event, callback)
                elif event == 'update_detection_settings':
                    self.detection_view.register_callback(event, callback)
                elif event == 'refresh_plugins':
                    # This one uses trigger_callback wrapper
                    self.detection_view.register_callback(event, self._trigger_callback('refresh_plugins'))
                else:
                    self.detection_view.register_callback(event, callback)
                print(f"   ✅ {event}")
            print("✅ All detection callbacks registered successfully")
        else:
            print("❌ No detection view available for callback registration")
    
    def register_plugin_callbacks(self, callbacks: Dict[str, Callable]) -> None:
        """Register plugin callbacks with the plugin view"""
        if self.plugin_view:
            print(f"📝 Registering {len(callbacks)} plugin callbacks...")
            for event, callback in callbacks.items():
                if event in ['refresh_plugins', 'load_plugin', 'plugin_settings']:
                    # These use trigger_callback wrapper
                    self.plugin_view.register_callback(event, self._trigger_callback(event))
                else:
                    self.plugin_view.register_callback(event, callback)
                print(f"   ✅ {event}")
            print("✅ All plugin callbacks registered successfully")
        else:
            print("❌ No plugin view available for callback registration")