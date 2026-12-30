"""Make the seesaw package importable when a script is run from any directory."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'extras' / 'dynamic_dose'))
