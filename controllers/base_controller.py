"""
Base controller class for common functionality
"""
from abc import ABC, abstractmethod
from typing import Dict, Any, Optional

class BaseController(ABC):
    """Base controller with common functionality"""
    
    def __init__(self, main_controller=None):
        self.main_controller = main_controller
        self.is_active = False
    
    @abstractmethod
    def initialize(self) -> bool:
        """Initialize the controller"""
        pass
    
    @abstractmethod
    def cleanup(self) -> None:
        """Cleanup controller resources"""
        pass
    
    def activate(self) -> None:
        """Activate this controller"""
        self.is_active = True
    
    def deactivate(self) -> None:
        """Deactivate this controller"""
        self.is_active = False