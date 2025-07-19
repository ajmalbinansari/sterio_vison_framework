from dataclasses import dataclass
import numpy as np

@dataclass
class Point3D:
    """3D point in space"""
    x: float
    y: float
    z: float
    confidence: float = 1.0
    
    def distance_to(self, other: 'Point3D') -> float:
        """Calculate Euclidean distance to another point"""
        return np.sqrt((self.x - other.x)**2 + 
                      (self.y - other.y)**2 + 
                      (self.z - other.z)**2)