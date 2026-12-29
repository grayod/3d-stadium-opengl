"""Where asset files live, resolved from the project root."""

import os

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def asset_path(*parts):
    return os.path.join(PROJECT_ROOT, "assets", *parts)


def shader_path(name):
    return asset_path("shaders", name)


def texture_path(name):
    return asset_path("textures", name)
