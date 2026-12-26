
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from routes.dashboard import router as dashboard_router
from routes.chat import router as chat_router
from routes.comparison import router as comparison_router
from routes.reports import router as reports_router


# =========================================
# PROJECT CONFIGURATION
# =========================================

BASE_DIR = Path(__file__).resolve().parent

app = FastAPI(
    title="AI-Powered Investor Intelligence Platform",
    description="Financial intelligence powered by local AI and RAG.",
    version="1.0.0"
)


# =========================================
# STATIC FILES AND TEMPLATES
# =========================================

app.mount(
    "/static",
    StaticFiles(directory=BASE_DIR / "static"),
    name="static"
)

templates = Jinja2Templates(
    directory=BASE_DIR / "templates"
)


# =========================================
# REGISTER API ROUTERS
# =========================================

app.include_router(dashboard_router)
app.include_router(chat_router)
app.include_router(comparison_router)
app.include_router(reports_router)


# =========================================
# DASHBOARD
# =========================================

@app.get("/")
def home(request: Request):
    return templates.TemplateResponse(
        request=request,
        name="dashboard.html",
        context={}
    )


# =========================================
# AI RESEARCH
# =========================================

@app.get("/research")
def research_page(request: Request):
    return templates.TemplateResponse(
        request=request,
        name="ai_research.html",
        context={}
    )


# =========================================
# COMPANY COMPARISON
# =========================================

@app.get("/comparison")
def comparison_page(request: Request):
    return templates.TemplateResponse(
        request=request,
        name="comparison.html",
        context={}
    )


# =========================================
# REPORTS
# =========================================

@app.get("/reports")
def reports_page(request: Request):
    return templates.TemplateResponse(
        request=request,
        name="reports.html",
        context={}
    )


# =========================================
# HEALTH CHECK
# =========================================

@app.get("/health")
def health_check():
    return {
        "status": "healthy",
        "application": "Investor Intelligence Platform"
    }
