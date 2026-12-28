"""Load the same source embedded in the Go binary in a development checkout.

Wheels put python_ast.py directly at this module path. Resolve only against
this checkout, independently of the package names in the scanned project.
"""

from importlib.util import spec_from_file_location
from pathlib import Path
import sys

_source = Path(__file__).resolve().parents[1] / "sdk/go/autograph/python_ast.py"
_spec = spec_from_file_location(__name__, _source)
_spec.loader.exec_module(sys.modules[__name__])
