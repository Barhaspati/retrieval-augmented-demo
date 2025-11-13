"""Entry point for launching the FastAPI application with Uvicorn."""
from __future__ import annotations

import os

import uvicorn


def main() -> None:
    """Run the FastAPI server."""
    host = os.getenv("APP_HOST", "0.0.0.0")
    port = int(os.getenv("APP_PORT", "8000"))
    uvicorn.run("app.api:app", host=host, port=port, reload=os.getenv("APP_RELOAD", "0") == "1")


if __name__ == "__main__":  # pragma: no cover
    main()
