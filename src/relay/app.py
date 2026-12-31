"""HTTP application for the Relay inference service."""

from fastapi import FastAPI

from relay import __version__


def create_app() -> FastAPI:
    """Create the Relay API application.

    Keeping construction in a factory makes the application easier to test
    and avoids loading model weights as an import-time side effect.
    """
    application = FastAPI(
        title="Relay Inference Server",
        version=__version__,
        description="An experimental API for serving large language models.",
    )

    @application.get("/health", tags=["operations"])
    async def health() -> dict[str, str]:
        """Return process-level health without requiring a loaded model."""
        return {
            "status": "ok",
            "service": "relay",
            "version": __version__,
        }

    return application


app = create_app()
