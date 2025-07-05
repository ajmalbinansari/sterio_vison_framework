# views/main_view.py (updated)
"""
Enhanced main view with plugin management and object detection
"""
import tkinter as tk
from tkinter import ttk, messagebox, filedialog
from typing import Callable, Optional, Dict, Any
from abc import ABC, abstractmethod
from .plugin_view import PluginView
from .object_detection_view import ObjectDetectionView

class IMainView(ABC):
    """Interface for main view"""
    
    @abstractmethod
    def setup_ui(self) -> None:
        pass
    
    @abstractmethod
    def update_status(self, message: str) -> None:
        pass

class MainView(IMainView):
    """Enhanced main view with plugin management and object detection"""
    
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
        
        # Object Detection menu
        detection_menu = tk.Menu(menubar, tearoff=0)
        menubar.add_cascade(label="Object Detection", menu=detection_menu)
        detection_menu.add_command(label="Live Detection", command=self._trigger_callback('show_object_detection'))
        detection_menu.add_separator()
        detection_menu.add_command(label="Detection Settings", command=self._trigger_callback('detection_settings'))
        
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
        
        # Object Detection tab
        detection_frame = ttk.Frame(self.notebook)
        self.notebook.add(detection_frame, text="Object Detection")
        self.detection_view = ObjectDetectionView(detection_frame)
        
        # Plugin management tab
        plugin_frame = ttk.Frame(self.notebook)
        self.notebook.add(plugin_frame, text="Plugin Manager")
        self.plugin_view = PluginView(plugin_frame)
        
        # Register callbacks
        self._register_detection_callbacks()
        self._register_plugin_callbacks()
    
    
    def _register_detection_callbacks(self):
        """Register object detection view callbacks - FIXED VERSION"""
        if self.detection_view:
            # These callbacks don't need arguments - use _trigger_callback
            self.detection_view.register_callback('refresh_plugins', self._trigger_callback('refresh_plugins'))
            
            # These callbacks need arguments - register directly from controller
            if 'detection_plugin_selected' in self.callbacks:
                self.detection_view.register_callback('plugin_selected', self.callbacks['detection_plugin_selected'])
            
            if 'detection_started' in self.callbacks:
                self.detection_view.register_callback('detection_started', self.callbacks['detection_started'])
                
            if 'detection_stopped' in self.callbacks:
                self.detection_view.register_callback('detection_stopped', self.callbacks['detection_stopped'])
                
            # This is the critical one that needs the frame argument
            if 'detect_frame' in self.callbacks:
                self.detection_view.register_callback('detect_frame', self.callbacks['detect_frame'])
                
            if 'update_detection_settings' in self.callbacks:
                self.detection_view.register_callback('update_detection_settings', self.callbacks['update_detection_settings'])
    
    def _register_plugin_callbacks(self):
        """Register plugin view callbacks"""
        if self.plugin_view:
            self.plugin_view.register_callback('refresh_plugins', self._trigger_callback('refresh_plugins'))
            self.plugin_view.register_callback('load_plugin', self._trigger_callback('load_plugin'))
            self.plugin_view.register_callback('plugin_settings', self._trigger_callback('plugin_settings'))
            self.plugin_view.register_callback('plugin_double_click', self._trigger_callback('plugin_double_click'))
    
    def _create_toolbar(self, parent: ttk.Frame) -> None:
        """Create toolbar"""
        toolbar_frame = ttk.Frame(parent)
        toolbar_frame.grid(row=0, column=0, sticky=(tk.W, tk.E))
        
        ttk.Button(toolbar_frame, text="New", command=self._trigger_callback('file_new')).pack(side=tk.LEFT, padx=(0, 5))
        ttk.Button(toolbar_frame, text="Open", command=self._trigger_callback('file_open')).pack(side=tk.LEFT, padx=(0, 5))
        ttk.Button(toolbar_frame, text="Save", command=self._trigger_callback('file_save')).pack(side=tk.LEFT, padx=(0, 5))
        
        ttk.Separator(toolbar_frame, orient=tk.VERTICAL).pack(side=tk.LEFT, fill=tk.Y, padx=10)
        
        ttk.Button(toolbar_frame, text="Object Detection", command=self._trigger_callback('show_object_detection')).pack(side=tk.LEFT, padx=(0, 5))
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
            '<Control-d>': 'show_object_detection'
        }
        
        for shortcut, callback_name in shortcuts.items():
            self.root.bind(shortcut, lambda e, cb=callback_name: self._trigger_callback(cb)())
    
    # Object Detection methods
    def show_object_detection_tab(self) -> None:
        """Switch to object detection tab"""
        if self.notebook:
            self.notebook.select(1)  # Detection tab is index 1
    
    def update_detection_plugins(self, plugins: list) -> None:
        """Update available detection plugins"""
        if self.detection_view:
            self.detection_view.update_plugin_list(plugins)
    
    def get_detection_settings(self) -> Dict[str, Any]:
        """Get current detection settings"""
        if self.detection_view:
            return self.detection_view.get_detection_settings()
        return {}
    
    # Plugin-related view methods
    def update_plugin_display(self, plugins_data: Dict[str, Any]) -> None:
        """Update plugin display with new data"""
        if self.plugin_view:
            self.plugin_view.update_plugin_tree(plugins_data)
    
    def show_plugin_tab(self) -> None:
        """Switch to plugin management tab"""
        if self.notebook:
            self.notebook.select(2)  # Plugin tab is index 2
    
    # Existing methods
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
        # Cleanup detection view
        if self.detection_view:
            self.detection_view.cleanup()
        
        if 'window_closing' in self.callbacks:
            self.callbacks['window_closing']()