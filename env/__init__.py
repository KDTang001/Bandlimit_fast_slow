"""Environment package with PEP 562 lazy loading for native root env.py."""

import importlib
import importlib.util
import os
import sys
from types import ModuleType
from typing import List

_SUBMODULES = {"topo_community", "comm_channel", "graph_generator", "fs_env"}
_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_ROOT_ENV_PATH = os.path.join(_PROJECT_ROOT, "env.py")


def _load_root_env() -> ModuleType:
    """Lazily load native root env.py as '_root_env' without eager import."""
    if "_root_env" in sys.modules:
        return sys.modules["_root_env"]

    sys.modules.setdefault("TRAINING", False)
    if _PROJECT_ROOT not in sys.path:
        sys.path.insert(0, _PROJECT_ROOT)

    spec = importlib.util.spec_from_file_location("_root_env", _ROOT_ENV_PATH)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load native env module from {_ROOT_ENV_PATH}")

    module = importlib.util.module_from_spec(spec)
    sys.modules["_root_env"] = module
    spec.loader.exec_module(module)
    return module


def __getattr__(name: str):
    if name in _SUBMODULES:
        mod = importlib.import_module(f".{name}", __name__)
        globals()[name] = mod
        return mod

    root_env = _load_root_env()
    if hasattr(root_env, name):
        attr = getattr(root_env, name)
        if getattr(attr, "__module__", None) == "_root_env":
            try:
                attr.__module__ = __name__
            except (AttributeError, TypeError):
                pass
        globals()[name] = attr
        return attr

    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> List[str]:
    base = set(globals().keys()) | _SUBMODULES | {"Env"}
    return sorted(base)
