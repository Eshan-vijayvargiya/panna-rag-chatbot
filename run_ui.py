"""Run the FRONTEND (Streamlit). Press ▶ Run on this file (project root).
It launches `streamlit run frontend/app.py` for you."""
import sys, subprocess
from pathlib import Path
if __name__ == "__main__":
    app_path = Path(__file__).parent / "frontend" / "app.py"
    subprocess.run([sys.executable, "-m", "streamlit", "run", str(app_path)])
