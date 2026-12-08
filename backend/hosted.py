"""Serve the production browser bundle and the API at one origin."""
from fastapi.staticfiles import StaticFiles

from backend.config import ROOT
from backend.main import create_app

app = create_app()
app.mount("/", StaticFiles(directory=ROOT / "frontend/dist", html=True), name="frontend")
