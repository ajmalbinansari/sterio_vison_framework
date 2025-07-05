"""
Camera Manager Dialog for managing camera access and configuration
"""
import tkinter as tk
from tkinter import ttk, messagebox
from typing import Dict, List, Any
from src.core.services.camera_service import CameraService, CameraAccessMode, CameraConfig

class CameraManagerDialog:
    """Dialog for managing camera service and access"""
    
    def __init__(self, parent: tk.Tk, camera_service: CameraService):
        self.parent = parent
        self.camera_service = camera_service
        
        self.dialog = None
        self.camera_listbox = None
        self.status_text = None
        self.refresh_timer = None
        
    def show(self):
        """Show the camera manager dialog"""
        self.dialog = tk.Toplevel(self.parent)
        self.dialog.title("Camera Manager")
        self.dialog.geometry("600x500")
        self.dialog.transient(self.parent)
        self.dialog.grab_set()
        
        self.setup_ui()
        self.refresh_display()
        
        # Auto-refresh every 2 seconds
        self._schedule_refresh()
        
        # Center on parent
        self.dialog.geometry("+%d+%d" % (
            self.parent.winfo_rootx() + 50,
            self.parent.winfo_rooty() + 50
        ))
    
    def setup_ui(self):
        """Setup the camera manager UI"""
        # Main frame
        main_frame = ttk.Frame(self.dialog, padding="10")
        main_frame.grid(row=0, column=0, sticky=(tk.W, tk.E, tk.N, tk.S))
        
        self.dialog.columnconfigure(0, weight=1)
        self.dialog.rowconfigure(0, weight=1)
        main_frame.columnconfigure(1, weight=1)
        main_frame.rowconfigure(1, weight=1)
        
        # Title
        title_label = ttk.Label(main_frame, text="Camera Service Manager", 
                               font=("Arial", 12, "bold"))
        title_label.grid(row=0, column=0, columnspan=2, pady=(0, 10))
        
        # Camera list frame
        camera_frame = ttk.LabelFrame(main_frame, text="Available Cameras", padding="5")
        camera_frame.grid(row=1, column=0, columnspan=2, sticky=(tk.W, tk.E, tk.N, tk.S), pady=(0, 10))
        camera_frame.columnconfigure(0, weight=1)
        camera_frame.rowconfigure(0, weight=1)
        
        # Camera listbox with scrollbar
        listbox_frame = ttk.Frame(camera_frame)
        listbox_frame.grid(row=0, column=0, sticky=(tk.W, tk.E, tk.N, tk.S))
        listbox_frame.columnconfigure(0, weight=1)
        listbox_frame.rowconfigure(0, weight=1)
        
        self.camera_listbox = tk.Listbox(listbox_frame, height=6)
        self.camera_listbox.grid(row=0, column=0, sticky=(tk.W, tk.E, tk.N, tk.S))
        
        scrollbar = ttk.Scrollbar(listbox_frame, orient=tk.VERTICAL, command=self.camera_listbox.yview)
        scrollbar.grid(row=0, column=1, sticky=(tk.N, tk.S))
        self.camera_listbox.configure(yscrollcommand=scrollbar.set)
        
        # Status frame
        status_frame = ttk.LabelFrame(main_frame, text="Service Status", padding="5")
        status_frame.grid(row=2, column=0, columnspan=2, sticky=(tk.W, tk.E, tk.N, tk.S), pady=(0, 10))
        status_frame.columnconfigure(0, weight=1)
        status_frame.rowconfigure(0, weight=1)
        
        self.status_text = tk.Text(status_frame, height=8, wrap=tk.WORD)
        self.status_text.grid(row=0, column=0, sticky=(tk.W, tk.E, tk.N, tk.S))
        
        status_scrollbar = ttk.Scrollbar(status_frame, orient=tk.VERTICAL, command=self.status_text.yview)
        status_scrollbar.grid(row=0, column=1, sticky=(tk.N, tk.S))
        self.status_text.configure(yscrollcommand=status_scrollbar.set)
        
        # Button frame
        button_frame = ttk.Frame(main_frame)
        button_frame.grid(row=3, column=0, columnspan=2, sticky=(tk.W, tk.E))
        
        ttk.Button(button_frame, text="Refresh Cameras", 
                  command=self.refresh_cameras).pack(side=tk.LEFT, padx=(0, 5))
        ttk.Button(button_frame, text="Stop All Streaming", 
                  command=self.stop_streaming).pack(side=tk.LEFT, padx=(0, 5))
        ttk.Button(button_frame, text="Release All Access", 
                  command=self.release_all_access).pack(side=tk.LEFT, padx=(0, 5))
        
        ttk.Button(button_frame, text="Close", 
                  command=self.close_dialog).pack(side=tk.RIGHT)
    
    def refresh_display(self):
        """Refresh the camera manager display"""
        # Get camera status
        cameras = self.camera_service.get_available_cameras()
        status = self.camera_service.get_camera_status()
        
        # Update camera list
        self.camera_listbox.delete(0, tk.END)
        for camera in cameras:
            status_text = ""
            if camera['in_use']:
                owner = camera['exclusive_owner'] or "shared"
                status_text = f" (in use by {owner})"
            
            camera_text = f"Camera {camera['id']}: {camera['resolution']} @ {camera['fps']:.1f}fps{status_text}"
            self.camera_listbox.insert(tk.END, camera_text)
            
            # Color coding
            if camera['in_use']:
                self.camera_listbox.itemconfig(tk.END - 1, {'bg': '#ffeeee'})
        
        # Update status text
        self.status_text.delete(1.0, tk.END)
        
        status_info = f"Camera Service Status:\n"
        status_info += f"  Available cameras: {status['available_cameras']}\n"
        status_info += f"  Active cameras: {status['active_cameras']}\n"
        status_info += f"  Streaming active: {status['streaming_active']}\n"
        status_info += f"  Exclusive owner: {status['exclusive_owner'] or 'None'}\n\n"
        
        if status['active_consumers']:
            status_info += f"Active consumers:\n"
            for consumer in status['active_consumers']:
                status_info += f"  - {consumer}\n"
        else:
            status_info += "No active consumers\n"
        
        if status['frame_rates']:
            status_info += f"\nCurrent frame rates:\n"
            for camera_id, fps in status['frame_rates'].items():
                status_info += f"  Camera {camera_id}: {fps} fps\n"
        
        self.status_text.insert(1.0, status_info)
    
    def refresh_cameras(self):
        """Refresh camera discovery"""
        discovered = self.camera_service.discover_cameras()
        messagebox.showinfo("Camera Discovery", 
                           f"Discovered {len(discovered)} cameras: {discovered}")
        self.refresh_display()
    
    def stop_streaming(self):
        """Stop all camera streaming"""
        self.camera_service.stop_streaming_service()
        messagebox.showinfo("Streaming Stopped", "All camera streaming has been stopped.")
        self.refresh_display()
    
    def release_all_access(self):
        """Release all camera access"""
        status = self.camera_service.get_camera_status()
        consumers = status['active_consumers'].copy()
        
        for consumer in consumers:
            self.camera_service.release_camera_access(consumer)
        
        messagebox.showinfo("Access Released", 
                           f"Released camera access for {len(consumers)} consumers.")
        self.refresh_display()
    
    def close_dialog(self):
        """Close the dialog"""
        if self.refresh_timer:
            self.dialog.after_cancel(self.refresh_timer)
        self.dialog.destroy()
    
    def _schedule_refresh(self):
        """Schedule the next refresh"""
        if self.dialog and self.dialog.winfo_exists():
            self.refresh_display()
            self.refresh_timer = self.dialog.after(2000, self._schedule_refresh)