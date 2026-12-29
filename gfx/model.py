"""Minimal static glTF 2.0 loader for one triangle primitive.

Loads POSITION/NORMAL/TEXCOORD_0 + indices from a .gltf + .bin model. Returns
our interleaved (pos3, normal3, uv2) array; textures are returned as paths so
`gfx.texture.load_texture` can upload them. Poly Haven "arm" textures are
passed through unchanged.
"""

import json
import os
from dataclasses import dataclass

import numpy as np

FLOATS_PER_VERTEX = 8

COMPONENT = {
    5120: np.int8,
    5121: np.uint8,
    5122: np.int16,
    5123: np.uint16,
    5125: np.uint32,
    5126: np.float32,
}


@dataclass(frozen=True)
class LoadedModel:
    vertices: np.ndarray
    indices: np.ndarray
    base_color: str | None
    normal: str | None
    metallic_roughness: str | None
    material: str = ""


def load_gltf_mesh(gltf_path):
    """First primitive of the first mesh (the common single-part case)."""
    return load_gltf_meshes(gltf_path)[0]


def load_gltf_meshes(gltf_path):
    """Every primitive of every mesh, one LoadedModel each.

    A multi-material model (a tree with bark and leaves) is stored as several
    primitives, so callers that need all the parts use this instead.
    """
    with open(gltf_path, "r", encoding="utf-8") as handle:
        gltf = json.load(handle)

    base = os.path.dirname(gltf_path)
    blob = _read_buffer(gltf, base)
    return [_load_primitive(gltf, blob, base, primitive)
            for mesh in gltf["meshes"] for primitive in mesh["primitives"]]


def _load_primitive(gltf, blob, base, primitive):
    attributes = primitive["attributes"]
    positions = _accessor(gltf, blob, attributes["POSITION"], np.float32)
    normals = _accessor(gltf, blob, attributes["NORMAL"], np.float32)
    uvs = _accessor(gltf, blob, attributes.get("TEXCOORD_0"), np.float32)

    count = len(positions)
    if uvs is None:
        uvs = np.zeros((count, 2), dtype=np.float32)
    if normals is None:
        normals = np.zeros((count, 3), dtype=np.float32)

    vertices = np.zeros((count, FLOATS_PER_VERTEX), dtype=np.float32)
    vertices[:, 0:3] = positions
    vertices[:, 3:6] = normals
    vertices[:, 6:8] = uvs

    index_dtype = COMPONENT[gltf["accessors"][primitive["indices"]]["componentType"]]
    indices = _accessor(gltf, blob, primitive["indices"], index_dtype).reshape(-1)

    material = gltf["materials"][primitive.get("material", 0)]
    pbr = material.get("pbrMetallicRoughness", {})

    return LoadedModel(
        vertices=vertices.astype(np.float32),
        indices=indices.astype(np.uint32),
        base_color=_texture_uri(gltf, base, pbr.get("baseColorTexture")),
        normal=_texture_uri(gltf, base, material.get("normalTexture")),
        metallic_roughness=_texture_uri(gltf, base, pbr.get("metallicRoughnessTexture")),
        material=material.get("name", ""),
    )


def _read_buffer(gltf, base):
    buffer = gltf["buffers"][0]
    uri = buffer.get("uri")
    if uri is None:
        raise ValueError("embedded .glb buffers are not supported here")
    with open(os.path.join(base, uri), "rb") as handle:
        return handle.read()


def _accessor(gltf, blob, index, dtype):
    if index is None:
        return None
    accessor = gltf["accessors"][index]
    view = gltf["bufferViews"][accessor["bufferView"]]
    offset = view.get("byteOffset", 0) + accessor.get("byteOffset", 0)
    components = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}[accessor["type"]]
    count = accessor["count"] * components
    array = np.frombuffer(blob, dtype=np.dtype(dtype).newbyteorder("<"),
                          count=count, offset=offset)
    return array.reshape(accessor["count"], components).copy()


def _texture_uri(gltf, base, texture_info):
    if texture_info is None:
        return None
    source = gltf["textures"][texture_info["index"]]["source"]
    image = gltf["images"][source]
    return os.path.normpath(os.path.join(base, image["uri"]))
