"""Portable input/output locations, configurable without changing scientific code."""
from pathlib import Path
import os
ROOT=Path(__file__).resolve().parents[2]
RESULTS=Path(os.environ.get('DRC_OUTPUT_ROOT',str(ROOT/'results'))).resolve()
BUILD=ROOT/'build'
INSTANCE=Path(os.environ.get('DRC_INSTANCE',str(ROOT/'data/cache/uf50-01.cnf'))).resolve()
