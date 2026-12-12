from pathlib import Path
"""Make chumpy 0.70 importable on modern Python/numpy.

Two removals break it:
  * numpy>=1.24 dropped np.bool / np.int / np.float aliases;
  * Python>=3.11 dropped inspect.getargspec.

chumpy is only needed to unpickle the SMPL model, so a tiny compatibility shim
at the top of its package is enough -- no fork, no vendored copy.
"""

from __future__ import annotations

import pathlib
import sys

SITE = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else
                    str(Path.home() / "anaconda3/lib/python3.12/site-packages"))
INIT = SITE / "chumpy" / "__init__.py"

SHIM = '''# --- compatibility shim added by patch_chumpy.py ---
import numpy as _np

for _name, _val in (("bool", bool), ("int", int), ("float", float),
                    ("complex", complex), ("object", object),
                    ("unicode", str), ("str", str), ("long", int)):
    if not hasattr(_np, _name):
        setattr(_np, _name, _val)

import inspect as _inspect

if not hasattr(_inspect, "getargspec"):
    from collections import namedtuple as _namedtuple

    _ArgSpec = _namedtuple("ArgSpec", "args varargs keywords defaults")

    def _getargspec(func):
        spec = _inspect.getfullargspec(func)
        return _ArgSpec(spec.args, spec.varargs, spec.varkw, spec.defaults)

    _inspect.getargspec = _getargspec
# --- end shim ---

'''


def main() -> None:
    if not INIT.exists():
        raise SystemExit(f"chumpy not installed at {INIT}")
    text = INIT.read_text()
    if "compatibility shim added by patch_chumpy.py" in text:
        _head, _, tail = text.partition("# --- end shim ---\n\n")
        text = tail if tail else text
        INIT.write_text(SHIM + text)
        print(f"refreshed {INIT}")
        return
    INIT.write_text(SHIM + text)
    print(f"patched {INIT}")


if __name__ == "__main__":
    main()
