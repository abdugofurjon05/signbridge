"""Lets scripts import signbridge_ml without installing it."""
import sys
from pathlib import Path

ML_DIR = Path(__file__).resolve().parents[1]
ROOT = ML_DIR.parent
EXT_PUBLIC = ROOT / "extension" / "public"
if str(ML_DIR) not in sys.path:
    sys.path.insert(0, str(ML_DIR))
