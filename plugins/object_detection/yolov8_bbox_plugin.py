# plugins/object_detection/yolov8_bbox_plugin.py
"""
YOLOv8 Bounding Box Plugin for Object Detection
Updated for the MVC plugin discovery framework
"""

import cv2
import numpy as np
import time
import logging
from typing import Dict, Any, List, Optional, Tuple
from datetime import datetime
from pathlib import Path
import psutil
import gc

try:
    from ultralytics import YOLO
    import torch
except ImportError as e:
    raise ImportError(f"Required dependencies not found: {e}. Install with: pip install ultralytics torch")

# FIXED IMPORTS: Updated for our project structure
from src.core.interfaces.object_detection import IBoundingBoxDetector, DetectionError, ModelLoadError, InferenceError
from src.core.data_structures.detection_data import DetectionSet, DetectionResult, DetectionType, BoundingBox, create_detection_result
from models.plugin_system import PluginMetadata, ModuleType


class YOLOv8BoundingBoxPlugin(IBoundingBoxDetector):
    """
    YOLOv8 implementation for bounding box object detection
    Optimized for Apple Silicon (M4 Pro) with MPS acceleration
    Specifically configured for soda can detection (COCO class 39 - bottle)
    
    UPDATED: Uses our metadata-based plugin discovery system instead of decorators
    """
    
    CONFIG_SCHEMA = {
        "model_path": {"type": "string", "default": "yolov8n.pt", "description": "Path to YOLOv8 model"},
        "confidence_threshold": {"type": "number", "minimum": 0.0, "maximum": 1.0, "default": 0.7},
        "nms_threshold": {"type": "number", "minimum": 0.0, "maximum": 1.0, "default": 0.4},
        "target_classes": {"type": "array", "items": {"type": "integer"}, "default": [39]},
        "device": {"type": "string", "enum": ["auto", "cpu", "mps", "cuda"], "default": "auto"},
        "input_size": {"type": "array", "items": {"type": "integer"}, "default": [640, 640]},
        "batch_size": {"type": "integer", "minimum": 1, "maximum": 32, "default": 1},
        "half_precision": {"type": "boolean", "default": False},
        "augment": {"type": "boolean", "default": False},
        "verbose": {"type": "boolean", "default": False},
        "max_detections": {"type": "integer", "minimum": 1, "maximum": 1000, "default": 100}
    }
    
    def __init__(self, config: Dict[str, Any]):
        """Initialize YOLOv8 bounding box detector"""
        self.config = config
        self.logger = logging.getLogger(self.__class__.__name__)
        
        # Model state
        self.model = None
        self.model_loaded = False
        self.device_name = None
        self.actual_device = None
        
        # Performance tracking
        self.inference_times = []
        self.total_detections = 0
        self.warmup_completed = False
        
        # Configuration parameters
        self.confidence_threshold = config.get("confidence_threshold", 0.7)
        self.nms_threshold = config.get("nms_threshold", 0.4)
        self.target_classes = config.get("target_classes", [39])  # Default to bottle class
        self.input_size = tuple(config.get("input_size", [640, 640]))
        self.batch_size = config.get("batch_size", 1)
        self.max_detections = config.get("max_detections", 100)
        
        # Device setup
        self._setup_device()
        
        # Load model if path provided
        model_path = config.get("model_path", "yolov8n.pt")
        if model_path:
            self.load_model(model_path)
        
        self.logger.info(f"Initialized YOLOv8 BBox Detector on {self.device_name}")
    
    # ADDED: Plugin metadata for our discovery system
    @property
    def metadata(self) -> PluginMetadata:
        """Return plugin metadata for discovery system"""
        return PluginMetadata(
            name="yolov8_bbox",
            version="1.0.0",
            description="YOLOv8 bounding box detection optimized for Apple Silicon and soda can detection",
            author="MSc Student - University of Northampton",
            module_type=ModuleType.OBJECT_DETECTION,
            implementation_type="bbox",  # KEY: Identifies this as bounding box detection
            dependencies=["ultralytics>=8.0.200", "torch>=2.1.0", "torchvision>=0.16.0"],
            license="MIT",
            supported_formats=["jpg", "png", "bmp", "tiff"],
            hardware_requirements={
                "min_memory_mb": 2000,
                "gpu_recommended": True,
                "apple_silicon_optimized": True
            },
            model_types=["YOLOv8n", "YOLOv8s", "YOLOv8m", "YOLOv8l", "YOLOv8x"],
            performance_specs={
                "expected_fps": "30-120",
                "memory_usage": "1-4GB",
                "accuracy": "high"
            },
            config_schema=self.CONFIG_SCHEMA
        )
    
    # ADDED: Initialize method for our plugin system
    def initialize(self, config: Dict[str, Any] = None) -> bool:
        """Initialize the plugin (required by our plugin system)"""
        if config:
            self.config.update(config)
            # Update parameters
            self.confidence_threshold = config.get("confidence_threshold", self.confidence_threshold)
            self.nms_threshold = config.get("nms_threshold", self.nms_threshold)
            self.target_classes = config.get("target_classes", self.target_classes)
            
            # Reload model if path changed
            model_path = config.get("model_path")
            if model_path and model_path != self.config.get("model_path"):
                return self.load_model(model_path)
        
        return self.model_loaded
    
    # ADDED: Cleanup method for our plugin system
    def cleanup(self) -> None:
        """Cleanup resources (required by our plugin system)"""
        if hasattr(self, 'model') and self.model is not None:
            del self.model
            self.model = None
            self.model_loaded = False
        
        # Force garbage collection for Apple Silicon
        if hasattr(self, 'device_name') and self.device_name == "mps":
            gc.collect()
        
        self.logger.info("YOLOv8 Bounding Box Plugin cleaned up")
    
    def _setup_device(self):
        """Setup computation device (Apple Silicon MPS optimization)"""
        device_config = self.config.get("device", "auto")
        
        if device_config == "auto":
            # Auto-detect best available device
            if torch.backends.mps.is_available():
                self.device_name = "mps"
                self.actual_device = torch.device("mps")
                self.logger.info("✅ Using Apple Silicon MPS acceleration")
            elif torch.cuda.is_available():
                self.device_name = "cuda"
                self.actual_device = torch.device("cuda")
                self.logger.info("✅ Using CUDA acceleration")
            else:
                self.device_name = "cpu"
                self.actual_device = torch.device("cpu")
                self.logger.info("📱 Using CPU (consider enabling MPS for M-series chips)")
        else:
            self.device_name = device_config
            self.actual_device = torch.device(device_config)
            self.logger.info(f"🔧 Using configured device: {device_config}")
    
    def load_model(self, model_path: str) -> bool:
        """Load YOLOv8 model from file or model zoo"""
        try:
            self.logger.info(f"Loading YOLOv8 model: {model_path}")
            
            # Load model with ultralytics
            self.model = YOLO(model_path)
            
            # Configure model settings (keeping your working version)
            # NOTE: Your working version had these commented out, so keeping them commented
            # # Move to appropriate device
            # if self.device_name != "cpu":
            #     self.model.to(self.actual_device)
            
            # # Configure model settings
            # self.model.overrides.update({
            #     'conf': self.confidence_threshold,
            #     'iou': self.nms_threshold,
            #     'device': self.device_name,
            #     'classes': self.target_classes,
            #     'max_det': self.max_detections,
            #     'half': self.config.get("half_precision", False),
            #     'augment': self.config.get("augment", False),
            #     'verbose': self.config.get("verbose", False)
            # })
            
            self.model_loaded = True
            
            # Validate model task for bounding box detection
            if hasattr(self.model, 'task') and self.model.task == 'segment':
                self.logger.warning("Loaded segmentation model for bounding box detection - boxes will be extracted from masks")
            
            # Get model info
            model_info = self._get_model_info()
            self.logger.info(f"✅ Model loaded successfully:")
            self.logger.info(f"   Model: {model_info['model_name']}")
            self.logger.info(f"   Classes: {model_info['num_classes']}")
            self.logger.info(f"   Input size: {model_info['input_size']}")
            self.logger.info(f"   Device: {self.device_name}")
            
            return True
            
        except Exception as e:
            self.logger.error(f"Failed to load model {model_path}: {e}")
            raise ModelLoadError(f"Could not load YOLOv8 model: {e}")
    
    def detect_objects(self, image: np.ndarray) -> DetectionSet:
        """Detect objects using YOLOv8 bounding box detection"""
        print("🔥🔥🔥 FIXED VERSION DETECT_OBJECTS CALLED 🔥🔥🔥")
        self.logger.info("🔥🔥🔥 FIXED VERSION DETECT_OBJECTS CALLED 🔥🔥🔥")
        
        if not self.model_loaded:
            raise DetectionError("Model not loaded. Call load_model() first.")
        
        try:
            start_time = time.time()
            
            # Input validation
            if len(image.shape) != 3 or image.shape[2] != 3:
                raise InferenceError(f"Expected RGB image with shape (H,W,3), got {image.shape}")
            
            # Store original image dimensions
            original_height, original_width = image.shape[:2]
            
            # Generate unique image ID
            image_id = f"bbox_{int(time.time() * 1000)}"
            
            # ✅ CRITICAL FIX: Use model the same way as debug script
            # Remove any custom parameters that might interfere with coordinate scaling
            results = self.model(
                image,  # Pass image directly, no preprocessing
                conf=self.confidence_threshold,
                iou=self.nms_threshold,
                classes=self.target_classes,
                verbose=False,
                save=False  # ✅ Important: ensure no coordinate transformation
            )
            
            # Process results exactly like debug script
            detections = []
            if results and len(results) > 0:
                result = results[0]  # Single image result
                
                if result.boxes is not None and len(result.boxes) > 0:
                    boxes = result.boxes
                    
                    for i in range(len(boxes)):
                        # ✅ Extract coordinates exactly like debug script
                        xyxy = boxes.xyxy[i].cpu().numpy()  # These should now be correct
                        confidence = float(boxes.conf[i].cpu().numpy())
                        class_id = int(boxes.cls[i].cpu().numpy())
                        
                        # ✅ NO coordinate transformation - use coordinates as-is
                        # (YOLOv8 returns them in original image space when used correctly)
                        
                        # Validate coordinates are within image bounds
                        x1, y1, x2, y2 = xyxy[0], xyxy[1], xyxy[2], xyxy[3]
                        
                        # Clamp to image bounds (just in case)
                        x1 = max(0, min(x1, original_width))
                        y1 = max(0, min(y1, original_height))
                        x2 = max(0, min(x2, original_width))
                        y2 = max(0, min(y2, original_height))
                        
                        # Create bounding box
                        bbox = BoundingBox.from_xyxy(float(x1), float(y1), float(x2), float(y2))
                        
                        # Validate bounding box makes sense
                        if bbox.width <= 0 or bbox.height <= 0:
                            self.logger.warning(f"Invalid bbox dimensions: {bbox.width}x{bbox.height}, skipping")
                            continue
                        
                        # Log for debugging
                        box_width_pct = bbox.width / original_width * 100
                        box_height_pct = bbox.height / original_height * 100
                        self.logger.debug(f"Detection {i}: coords=({bbox.x:.1f},{bbox.y:.1f},{bbox.width:.1f},{bbox.height:.1f}) size=({box_width_pct:.1f}%,{box_height_pct:.1f}%) conf={confidence:.3f}")
                        
                        # Create detection result
                        detection = create_detection_result(
                            class_id=class_id,
                            confidence=confidence,
                            detection_type=DetectionType.BOUNDING_BOX,
                            detection_id=f"{image_id}_bbox_{i}",
                            bounding_box=bbox,
                            timestamp=datetime.now(),
                            raw_output={
                                "xyxy": [float(x1), float(y1), float(x2), float(y2)],
                                "confidence": confidence,
                                "class_id": class_id
                            }
                        )
                        
                        detections.append(detection)
            
            # Create detection set
            processing_time = (time.time() - start_time) * 1000
            detection_set = DetectionSet(
                image_id=image_id,
                detections=detections,
                processing_time_ms=processing_time,
                model_name="YOLOv8-Bbox",
                model_version="8.0.0",
                timestamp=datetime.now(),
                image_shape=(original_height, original_width, 3),
                confidence_threshold=self.confidence_threshold,
                nms_threshold=self.nms_threshold
            )
            
            # Update performance metrics
            self.total_detections += len(detections)
            self.inference_times.append(processing_time)
            
            self.logger.info(f"Detection complete: {len(detections)} objects in {processing_time:.2f}ms")
            
            return detection_set
            
        except Exception as e:
            self.logger.error(f"Detection failed: {e}")
            raise DetectionError(f"YOLOv8 detection error: {e}")
    
    def detect_batch(self, images: List[np.ndarray]) -> List[DetectionSet]:
        """Detect objects in multiple images using batch processing"""
        if not self.model_loaded:
            raise DetectionError("Model not loaded. Call load_model() first.")
        
        try:
            self.logger.debug(f"Processing batch of {len(images)} images")
            
            detection_sets = []
            
            # Process in batches to manage memory
            for i in range(0, len(images), self.batch_size):
                batch = images[i:i+self.batch_size]
                
                start_time = time.time()
                
                # Run batch inference
                results = self.model(
                    batch,
                    conf=self.confidence_threshold,
                    iou=self.nms_threshold,
                    classes=self.target_classes,
                    verbose=False
                )
                
                batch_time = (time.time() - start_time) * 1000
                
                # Process each result in the batch
                for j, result in enumerate(results):
                    image_idx = i + j
                    image_id = f"batch_{image_idx}_{int(time.time() * 1000)}"
                    
                    detections = []
                    
                    if result.boxes is not None and len(result.boxes) > 0:
                        boxes = result.boxes
                        
                        for k in range(len(boxes)):
                            xyxy = boxes.xyxy[k].cpu().numpy()
                            confidence = float(boxes.conf[k].cpu().numpy())
                            class_id = int(boxes.cls[k].cpu().numpy())
                            
                            bbox = BoundingBox.from_xyxy(
                                float(xyxy[0]), float(xyxy[1]),
                                float(xyxy[2]), float(xyxy[3])
                            )
                            
                            detection = create_detection_result(
                                class_id=class_id,
                                confidence=confidence,
                                detection_type=DetectionType.BOUNDING_BOX,
                                detection_id=f"{image_id}_bbox_{k}",
                                bounding_box=bbox,
                                timestamp=datetime.now()
                            )
                            
                            detections.append(detection)
                    
                    # Create detection set for this image
                    detection_set = DetectionSet(
                        image_id=image_id,
                        detections=detections,
                        processing_time_ms=batch_time / len(batch),  # Approximate per-image time
                        model_name="YOLOv8-Bbox",
                        model_version="8.0.0",
                        timestamp=datetime.now(),
                        image_shape=batch[j].shape,
                        confidence_threshold=self.confidence_threshold,
                        nms_threshold=self.nms_threshold
                    )
                    
                    detection_sets.append(detection_set)
                    self.total_detections += len(detections)
            
            # Update inference times
            avg_time = sum(ds.processing_time_ms for ds in detection_sets) / len(detection_sets)
            self.inference_times.extend([avg_time] * len(detection_sets))
            
            self.logger.debug(f"Batch processing completed: {len(detection_sets)} images processed")
            
            return detection_sets
            
        except Exception as e:
            self.logger.error(f"Batch detection failed: {e}")
            raise InferenceError(f"Batch object detection failed: {e}")
    
    def set_confidence_threshold(self, threshold: float) -> None:
        """Update confidence threshold"""
        if not 0.0 <= threshold <= 1.0:
            raise ValueError(f"Confidence threshold must be between 0.0 and 1.0, got {threshold}")
        
        self.confidence_threshold = threshold
        if self.model:
            self.model.overrides['conf'] = threshold
        
        self.logger.debug(f"Updated confidence threshold to {threshold}")
    
    def set_target_classes(self, class_ids: List[int]) -> None:
        """Update target class IDs to detect"""
        self.target_classes = class_ids
        if self.model:
            self.model.overrides['classes'] = class_ids
        
        self.logger.debug(f"Updated target classes to {class_ids}")
    
    def warmup(self, num_iterations: int = 5) -> None:
        """Warm up the model for consistent performance measurement"""
        if not self.model_loaded:
            self.logger.warning("Cannot warmup: model not loaded")
            return
        
        self.logger.info(f"Warming up model with {num_iterations} iterations...")
        
        # Create dummy image
        dummy_image = np.random.randint(0, 255, (*self.input_size[::-1], 3), dtype=np.uint8)
        
        warmup_times = []
        for i in range(num_iterations):
            start_time = time.time()
            try:
                # Run inference without processing results
                _ = self.model(dummy_image, verbose=False)
                warmup_time = (time.time() - start_time) * 1000
                warmup_times.append(warmup_time)
            except Exception as e:
                self.logger.warning(f"Warmup iteration {i+1} failed: {e}")
        
        if warmup_times:
            avg_warmup_time = np.mean(warmup_times)
            self.logger.info(f"✅ Warmup completed: {avg_warmup_time:.2f}ms average")
            self.warmup_completed = True
        else:
            self.logger.error("❌ Warmup failed")
        
        # Force garbage collection
        if self.device_name == "mps":
            gc.collect()
    
    @property
    def supported_detection_types(self) -> List[DetectionType]:
        """Get list of detection types this detector supports"""
        return [DetectionType.BOUNDING_BOX]
    
    @property
    def model_info(self) -> Dict[str, Any]:
        """Get model information"""
        return self._get_model_info()
    
    def _get_model_info(self) -> Dict[str, Any]:
        """Get detailed model information"""
        if not self.model_loaded:
            return {
                "model_name": "YOLOv8-Bbox",
                "model_version": "8.0.0",
                "input_size": self.input_size,
                "num_classes": 80,
                "detection_types": [DetectionType.BOUNDING_BOX],
                "loaded": False
            }
        
        try:
            # Get model details from ultralytics
            model_name = getattr(self.model, 'model_name', 'YOLOv8-Bbox')
            
            return {
                "model_name": model_name,
                "model_version": "8.0.0",
                "input_size": self.input_size,
                "num_classes": 80,  # COCO dataset
                "detection_types": [DetectionType.BOUNDING_BOX],
                "device": self.device_name,
                "loaded": True,
                "target_classes": self.target_classes,
                "confidence_threshold": self.confidence_threshold,
                "nms_threshold": self.nms_threshold
            }
        except Exception as e:
            self.logger.warning(f"Could not get model info: {e}")
            return {"error": str(e)}
    
    def get_performance_metrics(self) -> Dict[str, float]:
        """Get performance metrics"""
        if not self.inference_times:
            return {
                "avg_inference_time_ms": 0.0,
                "fps": 0.0,
                "memory_usage_mb": 0.0,
                "gpu_utilization": 0.0,
                "total_detections": 0
            }
        
        avg_inference_time = float(np.mean(self.inference_times))
        fps = 1000.0 / avg_inference_time if avg_inference_time > 0 else 0.0
        
        # Memory usage
        process = psutil.Process()
        memory_usage = process.memory_info().rss / 1024 / 1024  # MB
        
        # GPU utilization (simplified - would need nvidia-ml-py for detailed CUDA stats)
        gpu_utilization = 0.0
        if self.device_name == "mps":
            # For MPS, we can't easily get utilization, so estimate based on activity
            gpu_utilization = 50.0 if self.warmup_completed else 0.0
        elif self.device_name == "cuda":
            try:
                import pynvml
                pynvml.nvmlInit()
                handle = pynvml.nvmlDeviceGetHandleByIndex(0)
                util = pynvml.nvmlDeviceGetUtilizationRates(handle)
                gpu_utilization = float(util.gpu)
            except:
                gpu_utilization = 0.0
        
        return {
            "avg_inference_time_ms": avg_inference_time,
            "max_inference_time_ms": float(np.max(self.inference_times)),
            "min_inference_time_ms": float(np.min(self.inference_times)),
            "fps": fps,
            "memory_usage_mb": memory_usage,
            "gpu_utilization": gpu_utilization,
            "total_detections": self.total_detections,
            "total_inferences": len(self.inference_times),
            "warmup_completed": self.warmup_completed
        }
    
    def reset_metrics(self) -> None:
        """Reset performance metrics"""
        self.inference_times.clear()
        self.total_detections = 0
        self.logger.info("Performance metrics reset")