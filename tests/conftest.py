import sys
from pathlib import Path

skills = Path(__file__).resolve().parents[1] / "skills"
for skill in ("lets-manga", "lets-drawing"):
    sys.path.insert(0, str(skills / skill / "scripts"))
