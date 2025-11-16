"""
E-Mualim FastAPI Server
=======================
FastAPI server for behavior monitoring with automatic AI analysis.
Provides REST endpoints with automatic Swagger documentation.
"""

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel
import threading
import time
import signal
import sys
import os
import json
import glob
from typing import Optional, Dict, Any, List
from datetime import datetime

# Import modules
from behavior_module import BehaviorModule
from ai_analyzer import AIBehaviorAnalyzer

# ======================== FASTAPI APP SETUP ========================
app = FastAPI(
    title="E-Mualim Behavior Monitoring API",
    description="Real-time behavior monitoring with AI-powered analysis",
    version="3.1.0",
    docs_url="/docs",
    redoc_url="/redoc"
)

# Enable CORS for frontend integration
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Configure this for production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ======================== PYDANTIC MODELS ========================
class StartMonitoringRequest(BaseModel):
    username: Optional[str] = "student"


class BehaviorResponse(BaseModel):
    status: str
    data: Optional[Dict[str, Any]] = None
    message: Optional[str] = None


class HealthResponse(BaseModel):
    status: str
    service: str
    monitoring_active: bool
    username: Optional[str] = None
    ai_analyzer_ready: bool


class AIReportResponse(BaseModel):
    status: str
    report: Optional[Dict[str, Any]] = None
    message: Optional[str] = None


# ======================== GLOBAL STATE ========================
behavior_module = None
ai_analyzer = None
monitoring_thread = None
shutting_down = False


# ======================== API ENDPOINTS ========================

@app.get("/", tags=["General"])
async def root():
    """
    Root endpoint with API information.
    """
    return {
        "service": "E-Mualim Behavior Monitoring API",
        "version": "3.1.0",
        "status": "running",
        "documentation": "/docs",
        "endpoints": {
            "monitoring": {
                "/start_monitoring": "Start webcam monitoring (POST)",
                "/stop_monitoring": "Stop monitoring and generate AI report (POST)",
                "/get_behavior": "Get current behavior data (GET)"
            },
            "ai_analysis": {
                "/ai/analyze/{username}": "Generate AI report for user (POST)",
                "/ai/reports": "List all AI reports (GET)",
                "/ai/reports/{filename}": "Get specific AI report (GET)"
            },
            "health": {
                "/health": "System health check (GET)"
            }
        }
    }


@app.post("/start_monitoring", tags=["Monitoring"])
async def start_monitoring(request: StartMonitoringRequest):
    """
    Start behavior monitoring with webcam.
    
    Args:
        request: StartMonitoringRequest with optional username
        
    Returns:
        Status message with monitoring details
    """
    global behavior_module, monitoring_thread

    if shutting_down:
        raise HTTPException(status_code=503, detail="Server shutting down")

    # Stop existing session if running
    if behavior_module is not None and behavior_module.running:
        print("⚠️ Stopping existing session...")
        behavior_module.stop_monitoring()
        time.sleep(1)

    try:
        # Initialize behavior module
        username = request.username if request.username else "student"
        behavior_module = BehaviorModule(username=username)
        print(f"📦 BehaviorModule initialized for user: {username}")

        # Launch monitoring thread (non-blocking)
        def launch_camera():
            print("🎥 Starting behavior monitoring thread...")
            try:
                time.sleep(1)
                behavior_module.start_monitoring()
            except Exception as e:
                import traceback
                print(f"❌ Error in monitoring thread: {e}")
                traceback.print_exc()
            finally:
                # Generate AI report after session ends
                username = getattr(behavior_module, "username", "unknown")
                if ai_analyzer:
                    print(f"\n🤖 Generating AI report for {username} after session end...")
                    try:
                        report = ai_analyzer.generate_user_report(username)
                        ai_analyzer.print_report_summary(report)
                    except Exception as err:
                        print(f"⚠️ AI report generation failed: {err}")
                        import traceback
                        traceback.print_exc()
                print("🛑 Monitoring thread stopped.")

        monitoring_thread = threading.Thread(target=launch_camera, daemon=True)
        monitoring_thread.start()

        # Wait for monitoring to start
        time.sleep(2)

        return {
            "status": "success",
            "message": f"Behavior monitoring started for user: {username}",
            "username": username,
            "monitoring_active": behavior_module.running,
            "note": "AI report will be generated automatically when session ends"
        }

    except Exception as e:
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"Error starting monitoring: {str(e)}")


@app.post("/stop_monitoring", tags=["Monitoring"])
async def stop_monitoring():
    """
    Stop behavior monitoring and generate AI report.
    
    Returns:
        Status message with AI report generation confirmation
    """
    global behavior_module

    if shutting_down:
        raise HTTPException(status_code=503, detail="Server shutting down")

    if behavior_module is None:
        raise HTTPException(status_code=400, detail="No active monitoring session")

    if not behavior_module.running:
        raise HTTPException(status_code=400, detail="Monitoring is not running")

    try:
        username = behavior_module.username
        print(f"🛑 Stopping monitoring for {username}...")
        behavior_module.stop_monitoring()

        # Generate AI report
        if ai_analyzer:
            print(f"🤖 Running AI analysis for {username}...")
            report = ai_analyzer.generate_user_report(username)
            ai_analyzer.print_report_summary(report)
            
            return {
                "status": "success",
                "message": f"Monitoring stopped and AI report generated for {username}",
                "username": username,
                "report_summary": report.get('summary', {}),
                "ai_report_available": True
            }
        else:
            return {
                "status": "success",
                "message": f"Monitoring stopped for {username}",
                "username": username,
                "ai_report_available": False,
                "note": "AI analyzer not available"
            }

    except Exception as e:
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"Error stopping monitoring: {str(e)}")


@app.get("/get_behavior", response_model=BehaviorResponse, tags=["Monitoring"])
async def get_behavior():
    """
    Get current real-time behavior data.
    
    Returns:
        Current attention, emotion, and engagement metrics
    """
    if behavior_module is None or not behavior_module.running:
        raise HTTPException(
            status_code=503, 
            detail="Behavior module not running. Start monitoring first."
        )

    try:
        data = behavior_module.get_current_behavior()
        return {"status": "success", "data": data}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/ai/analyze/{username}", response_model=AIReportResponse, tags=["AI Analysis"])
async def generate_ai_report(username: str):
    """
    Generate AI analysis report for a specific user.
    Analyzes ALL historical sessions for this user.
    
    Args:
        username: Username to analyze
        
    Returns:
        Comprehensive AI analysis report
    """
    if not ai_analyzer:
        raise HTTPException(
            status_code=503, 
            detail="AI analyzer not available"
        )

    try:
        print(f"🤖 Generating AI report for {username}...")
        report = ai_analyzer.generate_user_report(username)
        
        if 'error' in report:
            raise HTTPException(status_code=404, detail=report['error'])
        
        ai_analyzer.print_report_summary(report)
        
        return {
            "status": "success",
            "report": report,
            "message": f"AI report generated successfully for {username}"
        }
        
    except HTTPException:
        raise
    except Exception as e:
        import traceback
        traceback.print_exc()
        raise HTTPException(
            status_code=500, 
            detail=f"Error generating AI report: {str(e)}"
        )


@app.get("/ai/reports", tags=["AI Analysis"])
async def list_ai_reports():
    """
    List all available AI analysis reports.
    
    Returns:
        List of AI reports with metadata
    """
    try:
        reports_dir = os.path.join("reports", "ai_reports")
        
        if not os.path.exists(reports_dir):
            return {
                "status": "success",
                "total_reports": 0,
                "reports": [],
                "message": "No AI reports found"
            }
        
        report_files = sorted(
            glob.glob(os.path.join(reports_dir, "ai_analysis_*.json")),
            reverse=True  # Most recent first
        )
        
        reports_list = []
        
        for filepath in report_files:
            try:
                with open(filepath, 'r', encoding='utf-8') as f:
                    report = json.load(f)
                
                info = report.get('report_info', {})
                summary = report.get('summary', {})
                
                reports_list.append({
                    "filename": os.path.basename(filepath),
                    "username": info.get('username', 'unknown'),
                    "generated_at": info.get('generated_at', 'unknown'),
                    "data_points": info.get('data_points_analyzed', 0),
                    "overall_engagement": summary.get('overall_engagement', 0),
                    "learning_style": summary.get('learning_style', 'unknown'),
                    "forecast": summary.get('future_forecast', 'unknown')
                })
            except Exception as e:
                print(f"⚠️ Error reading {filepath}: {e}")
        
        return {
            "status": "success",
            "total_reports": len(reports_list),
            "reports": reports_list
        }
        
    except Exception as e:
        raise HTTPException(
            status_code=500, 
            detail=f"Error listing reports: {str(e)}"
        )


@app.get("/ai/reports/{filename}", response_model=AIReportResponse, tags=["AI Analysis"])
async def get_ai_report(filename: str):
    """
    Get a specific AI analysis report.
    
    Args:
        filename: Report filename
        
    Returns:
        Full AI analysis report
    """
    # Security: prevent path traversal
    if '..' in filename or '/' in filename or '\\' in filename:
        raise HTTPException(status_code=400, detail="Invalid filename")
    
    try:
        filepath = os.path.join("reports", "ai_reports", filename)
        
        if not os.path.exists(filepath):
            raise HTTPException(status_code=404, detail="Report not found")
        
        with open(filepath, 'r', encoding='utf-8') as f:
            report = json.load(f)
        
        return {
            "status": "success",
            "report": report,
            "message": "Report retrieved successfully"
        }
        
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(
            status_code=500, 
            detail=f"Error reading report: {str(e)}"
        )


@app.get("/ai/reports/download/{filename}", tags=["AI Analysis"])
async def download_ai_report(filename: str):
    """
    Download AI report as JSON file.
    
    Args:
        filename: Report filename
        
    Returns:
        File download
    """
    # Security: prevent path traversal
    if '..' in filename or '/' in filename or '\\' in filename:
        raise HTTPException(status_code=400, detail="Invalid filename")
    
    filepath = os.path.join("reports", "ai_reports", filename)
    
    if not os.path.exists(filepath):
        raise HTTPException(status_code=404, detail="Report not found")
    
    return FileResponse(
        path=filepath,
        filename=filename,
        media_type='application/json'
    )


@app.get("/health", response_model=HealthResponse, tags=["General"])
async def health_check():
    """
    Check system health and status.
    
    Returns:
        System health status
    """
    is_running = behavior_module is not None and behavior_module.running
    
    return {
        "status": "healthy" if is_running else "idle",
        "service": "E-Mualim Behavior Module",
        "monitoring_active": is_running,
        "username": behavior_module.username if behavior_module and is_running else None,
        "ai_analyzer_ready": ai_analyzer is not None
    }


# ======================== SESSION REPORTS ========================

@app.get("/reports", tags=["Session Reports"])
async def list_session_reports():
    """
    List all session reports (from behavior module).
    
    Returns:
        List of session reports
    """
    try:
        reports_dir = "reports"
        
        if not os.path.exists(reports_dir):
            return {
                "status": "success",
                "total_reports": 0,
                "reports": []
            }
        
        report_files = sorted(
            glob.glob(os.path.join(reports_dir, "session_report_*.json")),
            reverse=True
        )
        
        reports_list = []
        
        for filepath in report_files[:20]:  # Last 20 reports
            try:
                with open(filepath, 'r', encoding='utf-8') as f:
                    report = json.load(f)
                
                session_info = report.get('session_info', {})
                engagement = report.get('engagement_metrics', {})
                attention = report.get('attention_metrics', {})
                
                reports_list.append({
                    "filename": os.path.basename(filepath),
                    "timestamp": session_info.get('timestamp', 'unknown'),
                    "duration": session_info.get('duration_formatted', 'unknown'),
                    "avg_engagement": engagement.get('average', 0),
                    "focused_percentage": attention.get('focused_percentage', 0)
                })
            except Exception as e:
                print(f"⚠️ Error reading {filepath}: {e}")
        
        return {
            "status": "success",
            "total_reports": len(reports_list),
            "reports": reports_list
        }
        
    except Exception as e:
        raise HTTPException(
            status_code=500, 
            detail=f"Error listing reports: {str(e)}"
        )


# ======================== SIGNAL HANDLER ========================
def signal_handler(sig, frame):
    """
    Graceful shutdown on Ctrl+C.
    """
    global shutting_down
    print("\n⚠️ Shutdown signal received...")
    shutting_down = True

    if behavior_module and behavior_module.running:
        try:
            username = behavior_module.username
            print(f"🛑 Stopping monitoring for {username}...")
            behavior_module.stop_monitoring()
            
            # Generate final AI report
            if ai_analyzer:
                print(f"🤖 Generating final AI report for {username}...")
                try:
                    report = ai_analyzer.generate_user_report(username)
                    ai_analyzer.print_report_summary(report)
                except Exception as e:
                    print(f"⚠️ Error generating final report: {e}")
        except Exception as e:
            print(f"⚠️ Error during shutdown: {e}")
    
    print("👋 Goodbye!")
    sys.exit(0)


# ======================== STARTUP & SHUTDOWN EVENTS ========================

@app.on_event("startup")
async def startup_event():
    """
    Initialize AI analyzer and signal handling.
    """
    global ai_analyzer
    
    print("\n" + "="*70)
    print("🚀 E-Mualim Behavior Monitoring System v3.1 (FastAPI)")
    print("="*70)
    print()

    # Register signal handlers
    signal.signal(signal.SIGINT, signal_handler)
    signal.signal(signal.SIGTERM, signal_handler)

    # Initialize AI analyzer
    try:
        print("🤖 Initializing AI Analyzer...")
        ai_analyzer = AIBehaviorAnalyzer()
        print("✅ AI Analyzer ready!")
    except Exception as e:
        print(f"❌ AI Analyzer initialization failed: {e}")
        ai_analyzer = None

    print("\n" + "="*70)
    print("✅ FastAPI Server Ready!")
    print("="*70)
    print("🌐 Interactive API Docs: http://127.0.0.1:8000/docs")
    print("📖 ReDoc: http://127.0.0.1:8000/redoc")
    print("🔥 API Base: http://127.0.0.1:8000")
    print("="*70 + "\n")


@app.on_event("shutdown")
async def shutdown_event():
    """
    Cleanup on FastAPI shutdown.
    """
    global shutting_down
    shutting_down = True

    if behavior_module and behavior_module.running:
        print("🛑 Stopping monitoring during shutdown...")
        behavior_module.stop_monitoring()


# ======================== MAIN ENTRY POINT ========================
if __name__ == "__main__":
    import uvicorn
    
    print("Starting FastAPI server...")
    
    uvicorn.run(
        "api_server:app",
        host="0.0.0.0",
        port=8000,
        reload=False,
        log_level="info"
    )