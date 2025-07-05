"""
Plugin management view components
"""
import tkinter as tk
from tkinter import ttk
from typing import Callable, Dict, Any, List
from models.plugin_system import ModuleType

class PluginView:
    """View for plugin management interface"""
    
    def __init__(self, parent_frame: ttk.Frame):
        self.parent_frame = parent_frame
        self.callbacks: Dict[str, Callable] = {}
        
        # UI components
        self.plugin_tree: Optional[ttk.Treeview] = None
        self.status_label: Optional[ttk.Label] = None
        self.refresh_button: Optional[ttk.Button] = None
        self.load_button: Optional[ttk.Button] = None
        
        self.setup_plugin_ui()
    
    def register_callback(self, event: str, callback: Callable) -> None:
        """Register callback for plugin events"""
        self.callbacks[event] = callback
    
    def setup_plugin_ui(self) -> None:
        """Setup the plugin management interface"""
        # Plugin management frame
        plugin_frame = ttk.LabelFrame(self.parent_frame, text="Plugin Management", padding="10")
        plugin_frame.pack(fill=tk.BOTH, expand=True, pady=(0, 10))
        
        # Toolbar
        toolbar = ttk.Frame(plugin_frame)
        toolbar.pack(fill=tk.X, pady=(0, 10))
        
        self.refresh_button = ttk.Button(
            toolbar, 
            text="Refresh Plugins", 
            command=self._trigger_callback('refresh_plugins')
        )
        self.refresh_button.pack(side=tk.LEFT, padx=(0, 5))
        
        self.load_button = ttk.Button(
            toolbar, 
            text="Load Plugin", 
            command=self._trigger_callback('load_plugin')
        )
        self.load_button.pack(side=tk.LEFT, padx=(0, 5))
        
        ttk.Button(
            toolbar, 
            text="Plugin Settings", 
            command=self._trigger_callback('plugin_settings')
        ).pack(side=tk.LEFT)
        
        # Plugin tree
        tree_frame = ttk.Frame(plugin_frame)
        tree_frame.pack(fill=tk.BOTH, expand=True)
        
        self.plugin_tree = ttk.Treeview(tree_frame, columns=("Version", "Author", "Status"), show="tree headings")
        self.plugin_tree.heading("#0", text="Plugin Name")
        self.plugin_tree.heading("Version", text="Version")
        self.plugin_tree.heading("Author", text="Author")
        self.plugin_tree.heading("Status", text="Status")
        
        # Column widths
        self.plugin_tree.column("#0", width=200)
        self.plugin_tree.column("Version", width=80)
        self.plugin_tree.column("Author", width=120)
        self.plugin_tree.column("Status", width=100)
        
        # Scrollbar
        scrollbar = ttk.Scrollbar(tree_frame, orient=tk.VERTICAL, command=self.plugin_tree.yview)
        self.plugin_tree.configure(yscrollcommand=scrollbar.set)
        
        self.plugin_tree.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        
        # Status bar
        self.status_label = ttk.Label(plugin_frame, text="No plugins loaded")
        self.status_label.pack(fill=tk.X, pady=(10, 0))
        
        # Bind double-click event
        self.plugin_tree.bind("<Double-1>", self._on_plugin_double_click)
    
    def update_plugin_tree(self, plugins_data: Dict[str, Any]) -> None:
        """Update the plugin tree with new data"""
        # Clear existing items
        for item in self.plugin_tree.get_children():
            self.plugin_tree.delete(item)
        
        # Add module type categories
        for module_type, plugins in plugins_data.items():
            if plugins:  # Only show categories that have plugins
                # Add category node
                category_node = self.plugin_tree.insert("", "end", text=module_type.replace("_", " ").title(), 
                                                       values=("", "", f"{len(plugins)} plugins"))
                
                
                # Add plugins under category
                for plugin_name, plugin_info in plugins.items():
                    if plugin_info:  # Make sure plugin_info is not None
                        if hasattr(plugin_info, 'metadata'):  # It's a PluginInfo object
                            name = plugin_info.metadata.name
                            version = plugin_info.metadata.version
                            author = plugin_info.metadata.author
                        else:  # It's a dictionary
                            name = plugin_info["name"]
                            version = plugin_info["version"] 
                            author = plugin_info["author"]
                        self.plugin_tree.insert(
                            category_node, "end", 
                            text=name,
                            values=(
                                version, 
                                author, 
                                "Available"
                            )
                        )
        
        # Expand all categories
        for item in self.plugin_tree.get_children():
            self.plugin_tree.item(item, open=True)
    
    def update_status(self, message: str) -> None:
        """Update status message"""
        if self.status_label:
            self.status_label.config(text=message)
    
    def _trigger_callback(self, event: str) -> Callable:
        """Create function that triggers registered callback"""
        def trigger():
            if event in self.callbacks:
                self.callbacks[event]()
        return trigger
    
    def _on_plugin_double_click(self, event) -> None:
        """Handle double-click on plugin"""
        selection = self.plugin_tree.selection()
        if selection and 'plugin_double_click' in self.callbacks:
            self.callbacks['plugin_double_click'](selection[0])