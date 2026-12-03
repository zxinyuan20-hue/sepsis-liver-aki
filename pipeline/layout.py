import os
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
V = Path(os.environ['STUDY_PRIVATE_DIR']).expanduser().resolve()
OUTPUT = Path(os.environ['STUDY_OUTPUT_DIR']).expanduser().resolve()
for folder in (V, OUTPUT):
    if folder == ROOT or ROOT in folder.parents:
        raise ValueError('Choose storage outside the release repository.')
    folder.mkdir(parents=True, exist_ok=True)
