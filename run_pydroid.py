#Pydroid run terminal
"""Start the Zero Lag ML web app from Pydroid 3 (Android).

Open this file in Pydroid 3 and press Run. It starts the web app on
http://127.0.0.1:8000 and keeps all data in the `data` folder next to this file.
Keep Pydroid open and the screen on while the observer runs.
"""
import os
import runpy
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
os.chdir(ROOT)
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
os.environ.setdefault("ZLENGINE_DATA_DIR", os.path.join(ROOT, "data"))

if __name__ == "__main__":
    sys.argv = ["zlengine", "serve", "--host", "127.0.0.1", "--port", "8000"]
    runpy.run_module("zlengine", run_name="__main__", alter_sys=True)
