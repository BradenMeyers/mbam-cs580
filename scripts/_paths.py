"""Folder layout shared by the local scripts.

  models/        relevon model files (torpedo_cgb.py, torpedo_cgb_28.py, torpedo_cgb_27.py)
  parameters/    parameter sets and parameter maps (parameters_cgb*.py, parameter_map_cgb_*.py)
  data/          statistical configuration and dataset
  noise_study/   model and parameter set used by the sensor-noise study (torpedo_cg_25)
  results/       local geodesic output (.npz)

relevon names uploaded artifacts from the file name, so the folder a file sits in does not matter for uploading.
Scripts load files by bare name (find("torpedo_cgb_28")), searching the folders above in order.
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MODELS = ROOT / "models"
PARAMS = ROOT / "parameters"
DATA = ROOT / "data"
NOISE_STUDY = ROOT / "noise_study"
RESULTS = ROOT / "results"


def find(name):
    """Path of <name>.py in models/, parameters/, data/ or noise_study/."""
    for d in (MODELS, PARAMS, DATA, NOISE_STUDY):
        p = d / f"{name}.py"
        if p.exists():
            return p
    raise FileNotFoundError(f"{name}.py not found in models/, parameters/, data/ or noise_study/")
