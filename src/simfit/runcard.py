"""Run card: a record of what produced a result."""
import hashlib, json, platform, sys
from pathlib import Path
import numpy as np, scipy
from . import __version__


def code_hash():
    h = hashlib.sha256()
    for f in sorted(Path(__file__).parent.rglob("*.py")):
        h.update(f.read_bytes())
    return h.hexdigest()[:16]


def make_runcard(**extra):
    return {"simfit": __version__, "code_hash": code_hash(), "python": sys.version.split()[0],
            "numpy": np.__version__, "scipy": scipy.__version__, "platform": platform.platform(), **extra}
