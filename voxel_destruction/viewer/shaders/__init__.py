"""WGSL shader sources."""

from importlib.resources import files


def load(name):
    """Reads a .wgsl shader by filename."""
    return files(__package__).joinpath(name).read_text()
