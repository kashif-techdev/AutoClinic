"""FastAPI application entry point."""

from fastapi import FastAPI

app = FastAPI(
    title="AutoClinic",
    description=(
        "Administrative appointment support for clinics and service businesses."
    ),
    version="0.1.0",
)


@app.get("/api/health", tags=["health"])
def health() -> dict[str, str]:
    """Report that the API process is responsive."""
    return {"status": "ok"}
