"""Run the BACKEND (FastAPI). Press ▶ Run on this file (it's in the project root)."""
import uvicorn
if __name__ == "__main__":
    uvicorn.run("app.main:app", host="127.0.0.1", port=8001, reload=True)
