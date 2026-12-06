import importlib
import sys

pkgs = ["fastapi", "uvicorn", "pydantic", "numpy", "scipy", "pandas", "openpyxl", "sklearn", "httpx"]
for p in pkgs:
    try:
        m = importlib.import_module(p)
        print(f"OK   {p:12s} {getattr(m, '__version__', '?')}")
    except Exception as e:
        print(f"MISS {p:12s} {e}")

print("python:", sys.version)
