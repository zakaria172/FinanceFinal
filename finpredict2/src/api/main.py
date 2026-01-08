from fastapi import FastAPI, Depends, Request
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse, RedirectResponse
from . import models, database, auth, investment
from pathlib import Path

models.Base.metadata.create_all(bind=database.engine)

app = FastAPI(debug=True)

app.include_router(auth.router)
app.include_router(investment.router)


@app.get("/login")
async def login_page():
    return FileResponse("dashboard/login.html")

# Mount the dashboard directory as static files at the root
# html=True allows serving index.html at /
BASE_DIR = Path(__file__).resolve().parent.parent.parent
DASHBOARD_DIR = BASE_DIR / "dashboard"

if not DASHBOARD_DIR.exists():
    # Fallback or create if missing (though it should exist)
    # This prevents the immediate crash if something is wrong with paths
    import os
    os.makedirs(DASHBOARD_DIR, exist_ok=True)

app.mount("/", StaticFiles(directory=str(DASHBOARD_DIR), html=True), name="static")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
