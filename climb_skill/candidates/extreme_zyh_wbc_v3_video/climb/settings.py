from pathlib import Path
import json
ROOT=Path(__file__).resolve().parents[1]
METHOD=json.loads((ROOT/'config/method.json').read_text())
