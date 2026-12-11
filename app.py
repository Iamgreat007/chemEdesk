"""FastAPI backend serving chemEdesk plant simulator, Warp Goal-Seek, and static UI."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from src.flowsheet import (
    compile_and_solve_flowsheet,
    get_preset,
    list_presets,
    run_flowsheet_goal_seek,
)
from src.thermo import SPECIES_DB, list_species
from src.warp_runtime import DEVICE, wp

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"

app = FastAPI(
    title="chemEdesk",
    description="Fritzing for Chemical Engineering — Differentiable Multiphase Plant Digital Twin",
    version="0.2.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


class SimulateRequest(BaseModel):
    drawflow: dict[str, Any] | None = None
    preset_id: str | None = None
    max_recycle_iter: int = Field(default=100, ge=5, le=500)
    recycle_tol: float = Field(default=1e-6, gt=0.0, le=1e-2)


class GoalSeekRequest(BaseModel):
    drawflow: dict[str, Any]
    node_id: str
    vary_param: str
    target_metric: str
    target_value: float
    bounds: tuple[float, float] | None = None
    tol_rel: float = Field(default=1e-3, gt=0.0, le=0.1)


@app.get("/")
def serve_index():
    """Serve static/index.html when built, else return API readiness JSON."""
    index_path = STATIC_DIR / "index.html"
    if index_path.exists():
        return FileResponse(str(index_path))
    return JSONResponse(
        {
            "app": "chemEdesk",
            "status": "backend_ready",
            "device": DEVICE,
            "message": "Static frontend not yet mounted; REST endpoints are active at /api/*.",
        }
    )


@app.get("/favicon.ico", include_in_schema=False)
def serve_favicon():
    """Avoid 404 browser console errors for /favicon.ico."""
    return Response(status_code=204)


@app.get("/api/health")
def api_health() -> dict[str, Any]:
    """Return backend health, active Warp device, and curated 13-species metadata."""
    return {
        "status": "ok",
        "device": DEVICE,
        "warp_version": wp.__version__,
        "species_count": len(SPECIES_DB),
        "species": list_species(),
    }


@app.get("/api/presets")
def api_presets() -> dict[str, Any]:
    """List all 4 one-click starter plant flowsheets."""
    return {"presets": list_presets()}


@app.get("/api/presets/{preset_id}")
def api_preset_detail(preset_id: str) -> dict[str, Any]:
    """Return a single starter plant preset by ID."""
    try:
        return get_preset(preset_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.post("/api/simulate")
def api_simulate(req: SimulateRequest) -> dict[str, Any]:
    """Compile and solve a Drawflow plant graph (or preset_id)."""
    try:
        if req.drawflow is not None:
            graph_json = req.drawflow
        elif req.preset_id is not None:
            graph_json = get_preset(req.preset_id)["drawflow"]
        else:
            raise ValueError("Request must supply either 'drawflow' or 'preset_id'.")
        return compile_and_solve_flowsheet(
            graph_json,
            max_recycle_iter=req.max_recycle_iter,
            recycle_tol=req.recycle_tol,
        )
    except (ValueError, KeyError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/goal-seek")
def api_goal_seek(req: GoalSeekRequest) -> dict[str, Any]:
    """Run wp.Tape() differentiable Goal-Seek on an HX or Mass Transfer node in the plant."""
    try:
        return run_flowsheet_goal_seek(
            drawflow_json=req.drawflow,
            node_id=req.node_id,
            vary_param=req.vary_param,
            target_metric=req.target_metric,
            target_value=req.target_value,
            bounds=req.bounds,
            tol_rel=req.tol_rel,
        )
    except (ValueError, KeyError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
