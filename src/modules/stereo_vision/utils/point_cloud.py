# src/modules/stereo_vision/utils/point_cloud.py

import numpy as np
import cv2
from typing import Optional, Tuple
import open3d as o3d


class PointCloudProcessor:
    """Utility class for point cloud processing operations"""
    
    @staticmethod
    def disparity_to_point_cloud(disparity: np.ndarray, 
                                Q_matrix: np.ndarray,
                                color_image: Optional[np.ndarray] = None,
                                min_disparity: float = 1.0,
                                max_depth: float = 5000.0) -> np.ndarray:
        """
        Convert disparity map to 3D point cloud
        
        Args:
            disparity: Disparity map (H, W)
            Q_matrix: Disparity-to-depth mapping matrix (4, 4)
            color_image: Optional color image for colored point cloud
            min_disparity: Minimum valid disparity value
            max_depth: Maximum depth in mm
            
        Returns:
            Point cloud array: (N, 3) or (N, 6) if colored [x, y, z] or [x, y, z, r, g, b]
        """
        # Reproject to 3D
        points_3d = cv2.reprojectImageTo3D(disparity, Q_matrix)
        
        # Create mask for valid points
        mask = (disparity > min_disparity) & (points_3d[:, :, 2] > 0) & (points_3d[:, :, 2] < max_depth)
        
        # Extract valid 3D points
        valid_points = points_3d[mask]
        
        if color_image is not None:
            # Add color information
            if color_image.shape[:2] == disparity.shape:
                colors = color_image[mask]
            else:
                # Resize color image to match disparity
                color_resized = cv2.resize(color_image, (disparity.shape[1], disparity.shape[0]))
                colors = color_resized[mask]
            
            # Combine points and colors
            point_cloud = np.hstack([valid_points, colors])
        else:
            point_cloud = valid_points
        
        return point_cloud
    
    @staticmethod
    def downsample_point_cloud(point_cloud: np.ndarray, 
                             voxel_size: float = 1.0) -> np.ndarray:
        """
        Downsample point cloud using voxel grid
        
        Args:
            point_cloud: Input point cloud (N, 3) or (N, 6)
            voxel_size: Voxel size for downsampling
            
        Returns:
            Downsampled point cloud
        """
        if len(point_cloud) == 0:
            return point_cloud
        
        # Use Open3D for voxel downsampling
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(point_cloud[:, :3])
        
        if point_cloud.shape[1] == 6:
            pcd.colors = o3d.utility.Vector3dVector(point_cloud[:, 3:6] / 255.0)
        
        # Downsample
        downsampled_pcd = pcd.voxel_down_sample(voxel_size)
        
        # Convert back to numpy
        points = np.asarray(downsampled_pcd.points)
        
        if point_cloud.shape[1] == 6 and downsampled_pcd.has_colors():
            colors = np.asarray(downsampled_pcd.colors) * 255
            return np.hstack([points, colors])
        else:
            return points
    
    @staticmethod
    def remove_outliers(point_cloud: np.ndarray, 
                       nb_neighbors: int = 20,
                       std_ratio: float = 2.0) -> np.ndarray:
        """
        Remove statistical outliers from point cloud
        
        Args:
            point_cloud: Input point cloud (N, 3) or (N, 6)
            nb_neighbors: Number of neighbors for statistics
            std_ratio: Standard deviation ratio threshold
            
        Returns:
            Filtered point cloud
        """
        if len(point_cloud) == 0:
            return point_cloud
        
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(point_cloud[:, :3])
        
        if point_cloud.shape[1] == 6:
            pcd.colors = o3d.utility.Vector3dVector(point_cloud[:, 3:6] / 255.0)
        
        # Remove outliers
        filtered_pcd, _ = pcd.remove_statistical_outlier(nb_neighbors, std_ratio)
        
        # Convert back to numpy
        points = np.asarray(filtered_pcd.points)
        
        if point_cloud.shape[1] == 6 and filtered_pcd.has_colors():
            colors = np.asarray(filtered_pcd.colors) * 255
            return np.hstack([points, colors])
        else:
            return points