import uvicorn
from fastapi import FastAPI, Request
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from fastapi.responses import HTMLResponse
import os
from pathlib import Path

app = FastAPI(
    title="Stereo Vision Detection Framework",
    description="Modular framework for 3D coordinate detection using stereo vision",
    version="1.0.0"
)

static_dir = Path("static")
templates_dir = Path("templates")

static_dir.mkdir(exist_ok=True)
templates_dir.mkdir(exist_ok=True)

app.mount("/static", StaticFiles(directory="static"), name="static")
templates = Jinja2Templates(directory="templates")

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

@app.get("/api/health")
async def health_check():
    
    return {"status": "healthy", "framework": "stereo-vision", "version": "1.0.0"}

@app.get("/api/modules")
async def get_modules():
    
    return {
        "modules": [],
        "total": 0,
        "message": "No modules registered yet"
    }

@app.get("/api/pipeline/status")
async def get_pipeline_status():
    
    return {
        "status": "idle",
        "configured": False,
        "message": "No pipeline configured"
    }

if __name__ == "__main__":
    print("🚀 Starting Stereo Vision Framework...")
    print("📱 Dashboard: http://localhost:8000")
    print("📊 API Docs: http://localhost:8000/docs")
    
    uvicorn.run(
        "main:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
        log_level="info"
    )