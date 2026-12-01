"""Folder layout of torpedo_cg, shared by the local scripts.

  models/       model files uploaded to relevon (torpedo_cg.py, torpedo_cg_25.py, ...)
  parameters/   parameter sets and parameter maps (parameters*.py, parameter_map_*.py)
  data/         stat-configs and datasets written by export_data.py
  results/      local job output (gitignored)

relevon names artifacts from the file name, so the folder a file sits in does not matter for uploading.
"""
from pathlib import Path

HERE = Path(__file__).resolve().parent
MODELS = HERE / "models"
PARAMS = HERE / "parameters"
DATA = HERE / "data"
RESULTS = HERE / "results"
SIM_DATA = HERE.parent / "sim" / "data"


def find(name):
    """Path of <name>.py in models/, parameters/ or data/."""
    for d in (MODELS, PARAMS, DATA):
        p = d / f"{name}.py"
        if p.exists():
            return p
    raise FileNotFoundError(f"{name}.py not found in models/, parameters/ or data/")
