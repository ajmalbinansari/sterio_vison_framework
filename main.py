# Enhanced main.py with stereo module integration
import sys
from pathlib import Path
import uvicorn
from fastapi import FastAPI, Request, HTTPException, UploadFile, File
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from fastapi.responses import HTMLResponse, JSONResponse
from pathlib import Path
import logging
from typing import List, Dict, Any
import json

# Framework imports
from src.core.registry.module_registry import get_global_registry
from src.modules.stereo_vision import SGBMStereoProcessor


project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

try:
    from src.modules.stereo_vision.implementations.sgbm_processor import SGBMStereoProcessor
    from src.modules.stereo_vision.implementations.bm_processor import BMStereoProcessor
    print(f"✅ Modules imported manually")
except ImportError as e:
    print(f"❌ Module import failed: {e}")

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(
    title="Stereo Vision Detection Framework",
    description="Modular framework for 3D coordinate detection using stereo vision",
    version="1.0.0"
)

# Setup static files and templates
static_dir = Path("static")
templates_dir = Path("templates")

static_dir.mkdir(exist_ok=True)
templates_dir.mkdir(exist_ok=True)

app.mount("/static", StaticFiles(directory="static"), name="static")
templates = Jinja2Templates(directory="templates")

# Initialize module registry
registry = get_global_registry()

# Global storage for active modules (in production, use database)
active_modules = {}

@app.get("/", response_class=HTMLResponse)
async def home(request: Request):
    return templates.TemplateResponse(
        "dashboard.html", 
        {"request": request, "title": "Stereo Vision Framework"}
    )

@app.get("/modules", response_class=HTMLResponse)
async def modules_page(request: Request):
    return templates.TemplateResponse(
        "modules.html", 
        {"request": request, "title": "Module Management"}
    )

@app.get("/pipeline", response_class=HTMLResponse)
async def pipeline_page(request: Request):
    return templates.TemplateResponse(
        "pipeline.html", 
        {"request": request, "title": "Pipeline Configuration"}
    )

# === API Endpoints ===

@app.get("/api/health")
async def health_check():
    """Health check endpoint"""
    return {
        "status": "healthy", 
        "framework": "stereo-vision", 
        "version": "1.0.0",
        "modules_loaded": len(active_modules)
    }

@app.get("/api/modules")
async def get_modules():
    """Get all available modules"""
    try:
        modules = registry.get_available_modules()
        
        modules_data = []
        for module in modules:
            modules_data.append({
                "name": module.name,
                "type": module.module_type.value,
                "version": module.version,
                "description": module.description,
                "author": module.author,
                "dependencies": module.dependencies,
                "config_schema": module.config_schema
            })
        
        return {
            "modules": modules_data,
            "total": len(modules_data)
        }
        
    except Exception as e:
        logger.error(f"Failed to get modules: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/api/modules/by-type/{module_type}")
async def get_modules_by_type(module_type: str):
    """Get modules by type"""
    try:
        from src.core.registry.decorators import ModuleType
        
        # Convert string to enum
        try:
            module_type_enum = ModuleType(module_type)
        except ValueError:
            raise HTTPException(status_code=400, detail=f"Invalid module type: {module_type}")
        
        modules = registry.get_available_modules(module_type_enum)
        
        modules_data = []
        for module in modules:
            modules_data.append({
                "name": module.name,
                "version": module.version,
                "description": module.description,
                "config_schema": module.config_schema
            })
        
        return {
            "module_type": module_type,
            "modules": modules_data,
            "total": len(modules_data)
        }
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Failed to get modules by type: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/api/modules/{module_name}/create")
async def create_module_instance(module_name: str, config: Dict[str, Any]):
    """Create an instance of a module"""
    try:
        # Create module instance
        module_instance = registry.create_module(module_name, config)
        
        # Store in active modules (use a unique ID in production)
        instance_id = f"{module_name}_{len(active_modules)}"
        active_modules[instance_id] = {
            "instance": module_instance,
            "name": module_name,
            "config": config,
            "created": True
        }
        
        return {
            "success": True,
            "instance_id": instance_id,
            "module_name": module_name,
            "message": f"Module {module_name} created successfully"
        }
        
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:
        logger.error(f"Failed to create module {module_name}: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/api/modules/active")
async def get_active_modules():
    """Get all active module instances"""
    active_info = {}
    
    for instance_id, module_data in active_modules.items():
        instance = module_data["instance"]
        
        # Get module-specific status
        status = {"created": True}
        if hasattr(instance, 'is_calibrated'):
            status["calibrated"] = instance.is_calibrated
        if hasattr(instance, 'baseline_distance'):
            status["baseline_distance"] = instance.baseline_distance
        
        active_info[instance_id] = {
            "name": module_data["name"],
            "config": module_data["config"],
            "status": status
        }
    
    return {
        "active_modules": active_info,
        "total": len(active_modules)
    }

@app.delete("/api/modules/active/{instance_id}")
async def delete_module_instance(instance_id: str):
    """Delete an active module instance"""
    if instance_id not in active_modules:
        raise HTTPException(status_code=404, detail=f"Module instance {instance_id} not found")
    
    try:
        del active_modules[instance_id]
        return {
            "success": True,
            "message": f"Module instance {instance_id} deleted"
        }
    except Exception as e:
        logger.error(f"Failed to delete module instance {instance_id}: {e}")
        raise HTTPException(status_code=500, detail=str(e))

# === Stereo Vision Specific Endpoints ===

@app.post("/api/stereo/{instance_id}/calibrate")
async def calibrate_stereo_module(instance_id: str, calibration_data: Dict[str, Any]):
    """Calibrate a stereo vision module"""
    if instance_id not in active_modules:
        raise HTTPException(status_code=404, detail="Module instance not found")
    
    module_instance = active_modules[instance_id]["instance"]
    
    # Check if it's a stereo vision module
    if not isinstance(module_instance, SGBMStereoProcessor):
        raise HTTPException(status_code=400, detail="Module is not a stereo vision processor")
    
    try:
        # For demo purposes, simulate calibration
        # In real implementation, you would handle uploaded calibration images
        
        chessboard_size = tuple(calibration_data.get("chessboard_size", [9, 6]))
        square_size = calibration_data.get("square_size", 25.0)
        
        # This would need actual calibration images
        # success = module_instance.calibrate_cameras(calibration_images, chessboard_size, square_size)
        
        # For now, return a simulated response
        return {
            "success": False,
            "message": "Calibration endpoint implemented but requires image upload functionality",
            "chessboard_size": chessboard_size,
            "square_size": square_size
        }
        
    except Exception as e:
        logger.error(f"Calibration failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/api/stereo/{instance_id}/status")
async def get_stereo_status(instance_id: str):
    """Get status of a stereo vision module"""
    if instance_id not in active_modules:
        raise HTTPException(status_code=404, detail="Module instance not found")
    
    module_instance = active_modules[instance_id]["instance"]
    
    if not isinstance(module_instance, SGBMStereoProcessor):
        raise HTTPException(status_code=400, detail="Module is not a stereo vision processor")
    
    try:
        status = {
            "is_calibrated": module_instance.is_calibrated,
            "baseline_distance": module_instance.baseline_distance,
            "config": module_instance.config
        }
        
        if module_instance.is_calibrated:
            metrics = module_instance.get_calibration_quality_metrics()
            status["quality_metrics"] = metrics
        
        return status
        
    except Exception as e:
        logger.error(f"Failed to get stereo status: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/api/stereo/{instance_id}/load-calibration")
async def load_stereo_calibration(instance_id: str, calibration_file: UploadFile = File(...)):
    """Load calibration file for stereo module"""
    if instance_id not in active_modules:
        raise HTTPException(status_code=404, detail="Module instance not found")
    
    module_instance = active_modules[instance_id]["instance"]
    
    if not isinstance(module_instance, SGBMStereoProcessor):
        raise HTTPException(status_code=400, detail="Module is not a stereo vision processor")
    
    try:
        # Save uploaded file temporarily
        import tempfile
        with tempfile.NamedTemporaryFile(delete=False, suffix=".yaml") as temp_file:
            content = await calibration_file.read()
            temp_file.write(content)
            temp_file_path = temp_file.name
        
        # Load calibration
        success = module_instance.load_calibration(temp_file_path)
        
        # Clean up
        Path(temp_file_path).unlink(missing_ok=True)
        
        if success:
            return {
                "success": True,
                "message": "Calibration loaded successfully",
                "is_calibrated": module_instance.is_calibrated,
                "baseline_distance": module_instance.baseline_distance
            }
        else:
            raise HTTPException(status_code=400, detail="Failed to load calibration")
            
    except Exception as e:
        logger.error(f"Failed to load calibration: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/api/pipeline/status")
async def get_pipeline_status():
    """Get current pipeline status"""
    stereo_modules = [id for id, data in active_modules.items() 
                     if isinstance(data["instance"], SGBMStereoProcessor)]
    
    return {
        "status": "configured" if active_modules else "idle",
        "configured": len(active_modules) > 0,
        "active_modules": len(active_modules),
        "stereo_modules": len(stereo_modules),
        "modules": list(active_modules.keys())
    }

# === Development and Testing Endpoints ===

@app.post("/api/dev/create-demo-stereo")
async def create_demo_stereo_module():
    """Create a demo stereo module for testing"""
    try:
        config = {
            "algorithm": "SGBM",
            "block_size": 15,
            "num_disparities": 96,
            "min_disparity": 0,
            "uniqueness_ratio": 10,
            "speckle_window_size": 50,
            "speckle_range": 1,
            "disp12_max_diff": 1,
            "p1": 8,
            "p2": 32
        }
        
        module_instance = registry.create_module("SGBM-Processor", config)
        instance_id = f"demo_sgbm_{len(active_modules)}"
        
        active_modules[instance_id] = {
            "instance": module_instance,
            "name": "SGBM-Processor",
            "config": config,
            "created": True
        }
        
        return {
            "success": True,
            "instance_id": instance_id,
            "message": "Demo SGBM stereo module created",
            "config": config
        }
        
    except Exception as e:
        logger.error(f"Failed to create demo module: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/api/dev/registry-info")
async def get_registry_info():
    """Get detailed registry information for development"""
    try:
        modules_by_type = registry.list_modules()
        all_modules = registry.get_available_modules()
        
        detailed_info = {}
        for module in all_modules:
            detailed_info[module.name] = {
                "type": module.module_type.value,
                "version": module.version,
                "description": module.description,
                "author": module.author,
                "class_path": module.class_path,
                "dependencies": module.dependencies,
                "has_config_schema": len(module.config_schema) > 0
            }
        
        return {
            "modules_by_type": modules_by_type,
            "total_modules": len(all_modules),
            "detailed_info": detailed_info,
            "active_instances": len(active_modules)
        }
        
    except Exception as e:
        logger.error(f"Failed to get registry info: {e}")
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    print("🚀 Starting Enhanced Stereo Vision Framework...")
    print("📱 Dashboard: http://localhost:8000")
    print("📊 API Docs: http://localhost:8000/docs")
    print("🔍 Available endpoints:")
    print("   - GET  /api/modules - List all available modules")
    print("   - POST /api/modules/{name}/create - Create module instance")
    print("   - GET  /api/modules/active - List active modules")
    print("   - POST /api/dev/create-demo-stereo - Create demo SGBM module")
    print("   - GET  /api/dev/registry-info - Registry development info")
    
    # Initialize registry to discover modules
    logger.info(f"Discovered {len(registry.get_available_modules())} modules")
    
    uvicorn.run(
        "main:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
        log_level="info"
    )


# Add to requirements.txt
additional_requirements = """
# Additional dependencies for stereo vision module
pyyaml==6.0.1
python-multipart==0.0.6

# For file upload handling
aiofiles==23.2.0

# For testing
pytest-cov==4.1.0
pytest-mock==3.11.1
"""

# Quick test script
# test_framework.py

import requests
import json
from pathlib import Path

def test_framework_api():
    """Quick test of the framework API"""
    base_url = "http://localhost:8000"
    
    print("🧪 Testing Framework API...")
    
    # Test health check
    response = requests.get(f"{base_url}/api/health")
    print(f"Health Check: {response.json()}")
    
    # Test module listing
    response = requests.get(f"{base_url}/api/modules")
    modules_data = response.json()
    print(f"Available Modules: {modules_data['total']}")
    
    for module in modules_data['modules']:
        print(f"  - {module['name']} ({module['type']}) v{module['version']}")
    
    # Test creating demo stereo module
    response = requests.post(f"{base_url}/api/dev/create-demo-stereo")
    if response.status_code == 200:
        demo_data = response.json()
        print(f"Demo Module Created: {demo_data['instance_id']}")
        
        # Test stereo module status
        instance_id = demo_data['instance_id']
        response = requests.get(f"{base_url}/api/stereo/{instance_id}/status")
        status = response.json()
        print(f"Stereo Status: Calibrated={status['is_calibrated']}")
    
    # Test pipeline status
    response = requests.get(f"{base_url}/api/pipeline/status")
    pipeline_status = response.json()
    print(f"Pipeline Status: {pipeline_status['status']} ({pipeline_status['active_modules']} modules)")
    
    print("✅ Framework API test completed!")

if __name__ == "__main__":
    test_framework_api()