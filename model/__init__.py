"""Model package with PEP 562 lazy loading for native IR2 root model.py."""

import importlib
import importlib.util
import os
import sys

_ROOT_MODEL_NAME = "_root_model"
_ROOT_MODEL_EXPORTS = (
    "PolicyNet",
    "QNet",
    "SingleHeadAttention",
    "MultiHeadAttention",
    "Normalization",
    "EncoderLayer",
    "DecoderLayer",
    "Encoder",
    "Decoder",
)

__all__ = list(_ROOT_MODEL_EXPORTS) + ["attention_net"]


def _load_root_model():
    if _ROOT_MODEL_NAME in sys.modules:
        return sys.modules[_ROOT_MODEL_NAME]
    sys.modules.setdefault("TRAINING", False)
    root_model_path = os.path.abspath(
        os.path.join(os.path.dirname(os.path.dirname(__file__)), "model.py")
    )
    spec = importlib.util.spec_from_file_location(_ROOT_MODEL_NAME, root_model_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load root model.py from {root_model_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[_ROOT_MODEL_NAME] = module
    spec.loader.exec_module(module)

    # Rebind __module__ to "model" so Ray/cloudpickle serializes references as
    # model.<Symbol> instead of _root_model.<Symbol> (fresh workers lack _root_model).
    for obj in module.__dict__.values():
        if getattr(obj, "__module__", None) == _ROOT_MODEL_NAME:
            try:
                obj.__module__ = __name__
            except (AttributeError, TypeError):
                pass
    return module


def __getattr__(name: str):
    if name == "attention_net":
        mod = importlib.import_module("model.attention_net")
        globals()[name] = mod
        return mod
    if name in _ROOT_MODEL_EXPORTS:
        root_mod = _load_root_model()
        attr = getattr(root_mod, name)
        if getattr(attr, "__module__", None) == _ROOT_MODEL_NAME:
            try:
                attr.__module__ = __name__
            except (AttributeError, TypeError):
                pass
        globals()[name] = attr
        return attr
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return sorted(set(list(globals().keys()) + __all__))
