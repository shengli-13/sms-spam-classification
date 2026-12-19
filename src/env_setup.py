"""Runtime environment fix for the pre-installed course environment.

The ML environment's MKL thread layer can abort when it is loaded through the
base Anaconda ``PATH``; forcing the sequential MKL layer avoids that crash.
The ML environment's ``Library/bin`` directory also holds cuDNN 9, which torch
needs at import time, so it is prepended when present.  Both changes are
harmless on a normally activated environment.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("MKL_THREADING_LAYER", "SEQUENTIAL")

_library_bin = Path(sys.prefix) / "Library" / "bin"
if _library_bin.exists():
    _entries = os.environ.get("PATH", "").split(os.pathsep)
    if str(_library_bin).lower() not in {entry.lower() for entry in _entries}:
        os.environ["PATH"] = os.pathsep.join([str(_library_bin), * _entries])
