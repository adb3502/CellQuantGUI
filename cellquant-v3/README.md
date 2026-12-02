# CellQuant v3

High-throughput cell quantification and tracking for microscopy.

FastAPI + Svelte/TypeScript rebuild.

## Docker / web deployment (frozen)

The Docker web deployment (`docker-compose.yml`) is frozen. It is maintained from the
pre-desktop line until Phase 4 retires it. Do not rebuild it from the desktop-app branch or
from main after the desktop merge: the folder picker and the remembered browser sign-in
differ there. The Windows desktop app is described in `desktop/README.md`.
