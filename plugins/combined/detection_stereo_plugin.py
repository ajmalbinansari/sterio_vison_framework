# plugins/combined/detection_stereo_plugin.py
"""
Combined Object Detection + Stereo Vision Plugin
Processes only detected object regions for disparity mapping
"""

import cv2
import numpy as np
import time
import logging
from typing import Dict, Any, List, Optional, Tuple
from datetime import datetime
from pathlib import Path

from src.core.interfaces.object_detection import IObjectDetector
from src.core.interfaces.stereo_vision import IStereoVisionProcessor
from src.core.data_structures.detection_data import DetectionSet, DetectionResult, BoundingBox
from src.core.data_structures.image_data import StereoImagePair, CalibratedImagePair
from models.plugin_system import PluginMetadata, ModuleType


class RegionalDisparityResult:
    """Result containing disparity map for a specific detected region"""
    def __init__(self, detection: DetectionResult, disparity_patch: np.ndarray, 
                 global_bbox: BoundingBox, depth_stats: Dict[str, float]):
        self.detection = detection  # Original detection result
        self.disparity_patch = disparity_patch  # Cropped disparity map
        self.global_bbox = global_bbox  # Coordinates in full image
        self.depth_stats = depth_stats  # Min/max/mean depth
        self.timestamp = datetime.now()


class CombinedDetectionStereoPlugin:
    """
    Combined plugin that:
    1. Detects objects in stereo images
    2. Crops detected regions from both stereo images
    3. Computes disparity only for those regions
    4. Returns regional disparity maps
    """
    
    def __init__(self, config: Dict[str, Any]):
        """Initialize combined plugin"""
        self.config = config or {}
        self.logger = logging.getLogger(self.__class__.__name__)
        
        # Initialize sub-modules
        self.object_detector: Optional[IObjectDetector] = None
        self.stereo_processor: Optional[IStereoVisionProcessor] = None
        
        # Configuration
        self.padding_pixels = self.config.get("region_padding", 20)  # Extra padding around detected objects
        self.min_region_size = self.config.get("min_region_size", (64, 64))  # Minimum region size for stereo
        self.max_region_size = self.config.get("max_region_size", (512, 512))  # Maximum region size
        
        # Performance tracking
        self.performance_stats = {
            'total_processing_time_ms': 0,
            'detection_time_ms': 0,
            'stereo_time_ms': 0,
            'regions_processed': 0
        }
    
    def load_detection_plugin(self, plugin_instance: IObjectDetector) -> bool:
        """Load object detection plugin"""
        try:
            self.object_detector = plugin_instance
            self.logger.info(f"Loaded object detection plugin: {type(plugin_instance).__name__}")
            return True
        except Exception as e:
            self.logger.error(f"Failed to load detection plugin: {e}")
            return False
    
    def load_stereo_plugin(self, plugin_instance: IStereoVisionProcessor) -> bool:
        """Load stereo vision plugin"""
        try:
            self.stereo_processor = plugin_instance
            self.logger.info(f"Loaded stereo vision plugin: {type(plugin_instance).__name__}")
            return True
        except Exception as e:
            self.logger.error(f"Failed to load stereo plugin: {e}")
            return False
    
    def process_stereo_pair(self, stereo_pair: StereoImagePair) -> List[RegionalDisparityResult]:
        """
        Main processing function:
        1. Detect objects in left image
        2. Extract regions from both images
        3. Compute disparity for each region
        """
        if not self.object_detector or not self.stereo_processor:
            raise ValueError("Both detection and stereo plugins must be loaded")
        
        start_time = time.time()
        
        # Step 1: Detect objects in left image
        detection_start = time.time()
        detections = self.object_detector.detect_objects(stereo_pair.left_image)
        detection_time = (time.time() - detection_start) * 1000
        
        if not detections or not detections.detections:
            self.logger.info("No objects detected, skipping stereo processing")
            return []
        
        self.logger.info(f"Found {len(detections.detections)} objects, processing regions...")
        
        # Step 2: Process each detected region
        stereo_start = time.time()
        regional_results = []
        
        for i, detection in enumerate(detections.detections):
            try:
                # Extract region from both stereo images
                region_result = self._process_detection_region(
                    detection, stereo_pair, region_id=i
                )
                if region_result:
                    regional_results.append(region_result)
                    
            except Exception as e:
                self.logger.warning(f"Failed to process region {i}: {e}")
                continue
        
        stereo_time = (time.time() - stereo_start) * 1000
        total_time = (time.time() - start_time) * 1000
        
        # Update performance stats
        self.performance_stats.update({
            'total_processing_time_ms': total_time,
            'detection_time_ms': detection_time,
            'stereo_time_ms': stereo_time,
            'regions_processed': len(regional_results)
        })
        
        self.logger.info(f"Processed {len(regional_results)} regions in {total_time:.1f}ms")
        return regional_results
    
    def _process_detection_region(self, detection: DetectionResult, 
                                 stereo_pair: StereoImagePair, 
                                 region_id: int) -> Optional[RegionalDisparityResult]:
        """Process a single detected region for stereo vision"""
        
        if not detection.bounding_box:
            self.logger.warning(f"Detection {region_id} has no bounding box")
            return None
        
        bbox = detection.bounding_box
        
        # Step 1: Calculate padded region coordinates
        img_height, img_width = stereo_pair.left_image.shape[:2]
        
        # Add padding and ensure within image bounds
        x1 = max(0, int(bbox.x - self.padding_pixels))
        y1 = max(0, int(bbox.y - self.padding_pixels))
        x2 = min(img_width, int(bbox.x + bbox.width + self.padding_pixels))
        y2 = min(img_height, int(bbox.y + bbox.height + self.padding_pixels))
        
        region_width = x2 - x1
        region_height = y2 - y1
        
        # Check minimum size requirements
        if (region_width < self.min_region_size[0] or 
            region_height < self.min_region_size[1]):
            self.logger.warning(f"Region {region_id} too small: {region_width}x{region_height}")
            return None
        
        # Check maximum size (optional optimization)
        if (region_width > self.max_region_size[0] or 
            region_height > self.max_region_size[1]):
            self.logger.info(f"Region {region_id} too large, will be processed at full resolution")
        
        # Step 2: Crop regions from both stereo images
        left_region = stereo_pair.left_image[y1:y2, x1:x2]
        right_region = stereo_pair.right_image[y1:y2, x1:x2]
        
        # Step 3: Create regional stereo pair
        regional_stereo_pair = StereoImagePair(
            left_image=left_region,
            right_image=right_region,
            timestamp=stereo_pair.timestamp,
            image_id=f"{stereo_pair.image_id}_region_{region_id}"
        )
        
        try:
            # Step 4: Rectify regional images
            rectified_pair = self.stereo_processor.rectify_images(regional_stereo_pair)
            
            # Step 5: Compute disparity for this region only
            disparity_patch = self.stereo_processor.compute_disparity(rectified_pair)
            
            # Step 6: Calculate depth statistics
            depth_stats = self._calculate_depth_stats(disparity_patch)
            
            # Step 7: Create result with global coordinates
            global_bbox = BoundingBox(x=x1, y=y1, width=region_width, height=region_height)
            
            result = RegionalDisparityResult(
                detection=detection,
                disparity_patch=disparity_patch,
                global_bbox=global_bbox,
                depth_stats=depth_stats
            )
            
            self.logger.debug(f"Successfully processed region {region_id}: "
                            f"{region_width}x{region_height} at ({x1},{y1})")
            
            return result
            
        except Exception as e:
            self.logger.error(f"Stereo processing failed for region {region_id}: {e}")
            return None
    
    def _calculate_depth_stats(self, disparity_patch: np.ndarray) -> Dict[str, float]:
        """Calculate basic depth statistics for a disparity patch"""
        valid_disparities = disparity_patch[disparity_patch > 0]
        
        if len(valid_disparities) == 0:
            return {
                'min_disparity': 0.0,
                'max_disparity': 0.0,
                'mean_disparity': 0.0,
                'valid_pixel_percentage': 0.0
            }
        
        return {
            'min_disparity': float(np.min(valid_disparities)),
            'max_disparity': float(np.max(valid_disparities)),
            'mean_disparity': float(np.mean(valid_disparities)),
            'valid_pixel_percentage': (len(valid_disparities) / disparity_patch.size) * 100
        }
        
    def get_3d_coordinates(self, detection_result):
        """Convert detection + disparity to real-world XYZ coordinates"""
        bbox = detection_result.detection.bounding_box
        disparity_patch = detection_result.disparity_patch
        
        # Get center point of object
        center_x = bbox.x + bbox.width / 2
        center_y = bbox.y + bbox.height / 2
        
        # Get average disparity (depth)
        valid_disparities = disparity_patch[disparity_patch > 0]
        if len(valid_disparities) == 0:
            return None
        
        avg_disparity = np.mean(valid_disparities)
        
        # Convert to real-world coordinates (simplified)
        focal_length = 500  # From calibration
        baseline = 60       # Distance between cameras in mm
        
        Z = (focal_length * baseline) / avg_disparity  # Depth in mm
        X = (center_x - 320) * Z / focal_length        # X offset from center
        Y = (240 - center_y) * Z / focal_length        # Y offset from center
        
        return {"x": X, "y": Y, "z": Z, "label": detection_result.detection.class_name}
    
    def create_combined_disparity_map(self, regional_results: List[RegionalDisparityResult], 
                                    original_image_shape: Tuple[int, int]) -> np.ndarray:
        """
        Create a full-size disparity map with only detected regions filled
        Useful for visualization
        """
        height, width = original_image_shape[:2]
        combined_disparity = np.full((height, width), -1.0, dtype=np.float32)
        
        for result in regional_results:
            bbox = result.global_bbox
            x1, y1 = int(bbox.x), int(bbox.y)
            x2, y2 = x1 + int(bbox.width), y1 + int(bbox.height)
            
            # Ensure we don't exceed bounds
            patch_height, patch_width = result.disparity_patch.shape[:2]
            end_y = min(y2, y1 + patch_height)
            end_x = min(x2, x1 + patch_width)
            
            # Copy disparity patch to combined map
            combined_disparity[y1:end_y, x1:end_x] = result.disparity_patch[:end_y-y1, :end_x-x1]
        
        return combined_disparity
    
    def get_performance_metrics(self) -> Dict[str, Any]:
        """Get performance metrics"""
        return self.performance_stats.copy()
    
    def get_plugin_metadata(self) -> PluginMetadata:
        """Return plugin metadata"""
        return PluginMetadata(
            name="Combined Detection + Stereo Vision",
            version="1.0.0",
            description="Processes stereo vision only on detected object regions",
            author="Your Framework",
            module_type=ModuleType.STEREO_VISION,  # Could be a new combined type
            implementation_type="regional_processing"
        )


# Example usage function
def example_usage():
    """Example of how to use the combined plugin"""
    
    # Initialize combined plugin
    config = {
        "region_padding": 30,
        "min_region_size": (80, 80),
        "max_region_size": (400, 400)
    }
    
    combined_plugin = CombinedDetectionStereoPlugin(config)
    
    # Load your existing plugins
    # detection_plugin = YOLOv8BoundingBoxPlugin(detection_config)
    # stereo_plugin = SGBMStereoPlugin(stereo_config)
    
    # combined_plugin.load_detection_plugin(detection_plugin)
    # combined_plugin.load_stereo_plugin(stereo_plugin)
    
    # Process stereo pair
    # stereo_pair = StereoImagePair(left_image, right_image, datetime.now(), "test_001")
    # regional_results = combined_plugin.process_stereo_pair(stereo_pair)
    
    # Create visualization
    # combined_disparity = combined_plugin.create_combined_disparity_map(
    #     regional_results, left_image.shape
    # )
    
    print("Example setup complete!")


if __name__ == "__main__":
    example_usage()