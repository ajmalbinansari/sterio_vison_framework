# test_bottle_detection.py - Quick test for bottle detection
import cv2
import numpy as np
from models.plugin_system import PluginDiscoveryModel, ModuleType

def test_bottle_detection():
    """Test bottle detection with your YOLOv8 plugins"""
    print("🧪 Testing Bottle Detection...")
    
    # Initialize plugin system
    plugin_system = PluginDiscoveryModel("plugins")
    discovery = plugin_system.discover_plugins()
    
    print(f"Found {discovery['total_plugins_found']} plugins")
    
    # Get object detection plugins
    od_plugins = plugin_system.get_plugins_by_type(ModuleType.OBJECT_DETECTION)
    print(f"Object detection plugins: {list(od_plugins.keys())}")
    
    if not od_plugins:
        print("❌ No object detection plugins found")
        return
    
    # Load first available plugin
    plugin_name = list(od_plugins.keys())[0]
    print(f"🔍 Testing with plugin: {plugin_name}")
    
    config = {
        'confidence_threshold': 0.3,  # Lower threshold
        'target_classes': [39],       # Bottle class
        'device': 'auto'
    }
    
    instance_id = plugin_system.load_plugin(ModuleType.OBJECT_DETECTION, plugin_name, config)
    
    if not instance_id:
        print(f"❌ Failed to load plugin: {plugin_name}")
        return
    
    plugin_instance = plugin_system.get_loaded_plugin(instance_id)
    print(f"✅ Loaded plugin: {plugin_name}")
    
    # Test with camera
    print("📹 Testing with camera...")
    cap = cv2.VideoCapture(0, cv2.CAP_AVFOUNDATION)
    
    if not cap.isOpened():
        print("❌ Cannot open camera")
        return
    
    print("🔍 Press 'q' to quit, 's' to save frame")
    frame_count = 0
    
    while True:
        ret, frame = cap.read()
        if not ret:
            continue
        
        frame_count += 1
        
        # Run detection every 10 frames to reduce CPU load
        if frame_count % 10 == 0:
            try:
                # Convert BGR to RGB
                frame_rgb = frame[:, :, ::-1]
                
                # Run detection
                detection_set = plugin_instance.detect_objects(frame_rgb)
                
                if detection_set and detection_set.detections:
                    print(f"🎯 Frame {frame_count}: Found {len(detection_set.detections)} objects")
                    
                    # Draw detections
                    for det in detection_set.detections:
                        bbox = det.bounding_box
                        x1, y1 = int(bbox.x), int(bbox.y)
                        x2, y2 = int(bbox.x + bbox.width), int(bbox.y + bbox.height)
                        
                        # Draw bounding box
                        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                        
                        # Draw label
                        label = f"{det.class_name}: {det.confidence:.2f}"
                        cv2.putText(frame, label, (x1, y1 - 10), 
                                  cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                        
                        print(f"  - {det.class_name}: {det.confidence:.3f}")
                else:
                    if frame_count % 50 == 0:  # Print less frequently
                        print(f"📷 Frame {frame_count}: No bottles detected")
                        
            except Exception as e:
                print(f"❌ Detection error: {e}")
        
        # Show frame
        cv2.imshow('Bottle Detection Test', frame)
        
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('s'):
            cv2.imwrite(f'test_frame_{frame_count}.jpg', frame)
            print(f"💾 Saved test_frame_{frame_count}.jpg")
    
    cap.release()
    cv2.destroyAllWindows()
    
    # Cleanup
    plugin_system.unload_plugin(instance_id)
    print("✅ Test completed")

if __name__ == "__main__":
    test_bottle_detection()