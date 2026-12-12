"""Visualization of meshes and solutions without scikit-fem.

:mod:`skfemx.visuals.data` samples meshes and fields (the payload of the web
viewer); :mod:`skfemx.visuals.web` renders them with scikit-fem's
JavaScript viewer, which is shipped with skfemx.
"""

import importlib

_DEFAULT_BACKEND = "web"


def get_backend(name=None):
    """The backend module (only ``'web'`` is available in skfemx)."""
    name = _DEFAULT_BACKEND if name is None else name
    if name != "web":
        raise NotImplementedError(f"visuals backend '{name}' is not available in skfemx; use 'web'")
    return importlib.import_module("skfemx.visuals.web")
