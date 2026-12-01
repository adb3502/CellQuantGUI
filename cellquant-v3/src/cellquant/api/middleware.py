"""FastAPI middleware for CORS and error handling."""

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware


ALLOWED_ORIGINS = [
    "http://tauri.localhost",
    "tauri://localhost",
    "http://localhost:5173",
    "http://127.0.0.1:5173",
]


# Response headers the frontend reads cross-origin (CORS hides all but the
# safelisted ones otherwise): X-Vmin/X-Vmax on the heatmap images, and the
# download file name on the export and video-results routes.
EXPOSED_HEADERS = ["X-Vmin", "X-Vmax", "Content-Disposition"]


def setup_middleware(app: FastAPI):
    app.add_middleware(
        CORSMiddleware,
        allow_origins=ALLOWED_ORIGINS,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
        expose_headers=EXPOSED_HEADERS,
    )
