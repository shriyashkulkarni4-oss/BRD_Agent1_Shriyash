"""Page routes — serves Jinja2 HTML templates."""

from fastapi import APIRouter, Request
from fastapi.responses import HTMLResponse

router = APIRouter(tags=["pages"])


@router.get("/", response_class=HTMLResponse)
async def dashboard(request: Request):
    """Dashboard page."""
    return request.app.state.templates.TemplateResponse(request=request, name="dashboard.html", context={"request": request})


@router.get("/requirements", response_class=HTMLResponse)
async def requirements_page(request: Request):
    """Requirements input page."""
    return request.app.state.templates.TemplateResponse(request=request, name="requirements.html", context={"request": request})


@router.get("/knowledge", response_class=HTMLResponse)
async def knowledge_page(request: Request):
    """Knowledge base page."""
    return request.app.state.templates.TemplateResponse(request=request, name="knowledge.html", context={"request": request})


@router.get("/brd", response_class=HTMLResponse)
async def brd_page(request: Request):
    """BRD generation page."""
    return request.app.state.templates.TemplateResponse(request=request, name="brd.html", context={"request": request})


@router.get("/workflow", response_class=HTMLResponse)
async def workflow_page(request: Request):
    """Agent workflow visualization page."""
    return request.app.state.templates.TemplateResponse(request=request, name="workflow.html", context={"request": request})
