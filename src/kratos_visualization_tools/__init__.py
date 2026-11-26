"""Tools for visualizing Kratos simulation data."""
from importlib import import_module

__all__ = ["ParsedMdpa", "parse_mdpa", "parse_mdpa_data", "find_mdpa_from_project", "parse_project_parameters", "visualize_mdpa"]

_EXPORT_MODULES = {
    "ParsedMdpa": ".mdpa",
    "parse_mdpa": ".mdpa",
    "parse_mdpa_data": ".mdpa",
    "find_mdpa_from_project": ".project",
    "parse_project_parameters": ".project",
    "visualize_mdpa": ".visualization",
}


def __getattr__(name):
    module = _EXPORT_MODULES.get(name)
    if module is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(import_module(module, __name__), name)
    globals()[name] = value
    return value
