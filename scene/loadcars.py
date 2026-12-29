"""Load every parked car. Comment out `*load_cars(),` in scene/world.py."""

from dataclasses import dataclass
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import zipfile

import numpy as np

from gfx import math3d
from gfx.mesh import FLOATS_PER_VERTEX, Mesh
from gfx.model import COMPONENT
from gfx.paths import asset_path
from gfx.texture import load_texture, make_flat_texture
from scene import layout
from scene.objects import Obj
from scene.parking import parking_spots
from scene.surfaces import FLAT_NORMAL, surface

CAR_DOWNLOADS_DIR = Path(os.environ.get("STADIUM_CARS_DOWNLOADS",
                                        "/home/gray/Downloads"))
CAR_ASSETS_DIR = Path(asset_path("models", "cars"))
CAR_ZIP_NAMES = (
    "1970_dodge_charger_rt_fast_and_furious_edition.zip",
    "2009_bugatti_veyron_16.4.zip",
    "2011_nissan_gt-r_gt1_sumo_power_gt_21.zip",
    "2015_dodge_challenger_lbperformance.zip",
    "2022_apollo_project_evo.zip",
    "2025_bmw_m4_gt3_evo_g82.zip",
    "2025_rimac_nevera_r.zip",
    "2027_frank_stephenson_design_franknstein.zip",
    "dodge_challenger.zip",
    "dodge_charger_daytona_ev_2026.zip",
    "free_cyberpunk_hovercar.zip",
    "porsche_911_carrera_convertible_997.zip",
    "saic_z7_sedan.zip",
    "cee_newone_1200_mercedes-benz_o-500rs_bluetec_5.zip",
)
CAR_TARGET_LENGTH = 4.80
CAR_TARGET_WIDTH = 2.20
CAR_TARGET_HEIGHT = 1.70
CAR_CLEARANCE = 0.02
CAR_XZ_LONG_THRESHOLD = 1.05
ASSIMP_BIN = os.environ.get("ASSIMP_BIN", "assimp")


@dataclass
class CarPart:
    """One glTF primitive with its original material, textures and base color."""
    mesh: Mesh
    surface: dict
    tint: tuple
    name: str = ""


def load_cars():
    """Prepared zips -> glTF2, then one lit mesh per material in parking spots."""
    car_paths = prepare_car_assets()
    spots = parking_spots()
    if len(car_paths) > len(spots):
        raise RuntimeError(f"{len(car_paths)} cars but only {len(spots)} parking spots")

    cars = []
    for car_path, spot in zip(car_paths, spots):
        parts = load_car_parts(str(car_path))
        matrix = car_parking_matrix(parts_bounds(parts), spot)
        car_name = car_path.parent.name
        for index, part in enumerate(parts):
            name = f"{car_name} {part.name or index}"
            car = Obj(name, part.mesh, part.surface, model=matrix)
            car.tint = part.tint
            cars.append(car)
    return cars


def prepare_car_assets():
    """Extract known car zips and `assimp export ... -fgltf2` separate glTF+bin."""
    CAR_ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    for zip_name in CAR_ZIP_NAMES:
        prepare_car_zip(zip_name)
    car_paths = sorted(CAR_ASSETS_DIR.glob("*/scene.gltf"))
    if not car_paths:
        raise RuntimeError(f"no prepared car scene.gltf under {CAR_ASSETS_DIR}")
    return car_paths


def prepare_car_zip(zip_name):
    """One zip -> assets/models/cars/<slug>/scene.gltf + scene.bin."""
    stem = Path(zip_name).stem
    slug = re.sub(r"[^a-z0-9]+", "_", stem.lower()).strip("_")
    out_dir = CAR_ASSETS_DIR / slug
    output_gltf = out_dir / "scene.gltf"
    if output_gltf.exists():
        copy_car_textures(output_gltf, out_dir / "source", out_dir / "source")
        return output_gltf

    zip_path = CAR_DOWNLOADS_DIR / zip_name
    if not zip_path.exists():
        raise RuntimeError(f"missing car zip {zip_path}")

    source_dir = out_dir / "source"
    source_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path) as archive:
        archive.extractall(source_dir)
    source_gltf = find_scene_gltf(source_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    assimp = shutil.which(ASSIMP_BIN)
    if assimp is None:
        raise RuntimeError(f"assimp not found: {ASSIMP_BIN}")
    subprocess.run([assimp, "export", str(source_gltf), str(output_gltf),
                    "-fgltf2"], check=True)
    copy_car_textures(output_gltf, source_dir, source_gltf.parent)
    return output_gltf


def copy_car_textures(output_gltf, source_dir, source_model_dir):
    """Assimp keeps image URIs but writes them relative to output; copy pixels."""
    output_gltf = Path(output_gltf)
    source_roots = [Path(source_dir), Path(source_model_dir), output_gltf.parent / "source"]
    with open(output_gltf, "r", encoding="utf-8") as handle:
        gltf = json.load(handle)

    for image in gltf.get("images", []):
        uri = image.get("uri")
        if not uri or uri.startswith("data:"):
            continue
        destination = output_gltf.parent / uri
        if destination.exists():
            continue
        name = os.path.basename(uri)
        candidates = []
        for root in source_roots:
            candidates.extend([root / uri, root / name, root / "textures" / name])
            if root.exists():
                candidates.extend(root.rglob(name))
        source = next((path for path in candidates if path.exists() and path.is_file()), None)
        if source is None:
            continue                    # keep original color/material as fallback
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, destination)


def find_scene_gltf(source_dir):
    """Prefer `scene.gltf`, then any glTF inside an extracted car zip."""
    scenes = sorted(Path(source_dir).rglob("scene.gltf"))
    if scenes:
        return scenes[0]
    candidates = sorted(Path(source_dir).rglob("*.gltf"))
    if not candidates:
        raise RuntimeError(f"no scene.gltf in {source_dir}")
    return candidates[0]


def load_car_parts(gltf_path):
    """One CarPart per glTF triangle primitive, preserving material/texture/color."""
    gltf_path = Path(gltf_path)
    with open(gltf_path, "r", encoding="utf-8") as handle:
        gltf = json.load(handle)
    base = gltf_path.parent
    buffers = [read_buffer(gltf, base, i) for i in range(len(gltf.get("buffers", [])))]
    nodes = gltf.get("nodes", [])
    parts = []
    for root in scene_roots(gltf):
        walk_part_node(gltf, buffers, nodes, root, math3d.identity(), base, parts)
    if not parts:
        raise RuntimeError(f"no triangle geometry in {gltf_path}")
    return parts


def walk_part_node(gltf, buffers, nodes, index, parent, base, parts):
    """Depth-first glTF walk that keeps every primitive as a separate part."""
    node = nodes[index]
    world = parent @ node_matrix(node)
    if "mesh" in node:
        mesh = gltf["meshes"][node["mesh"]]
        mesh_name = mesh.get("name", "")
        for primitive in mesh["primitives"]:
            append_part(gltf, buffers, primitive, world, base, parts, mesh_name)
    for child in node.get("children", []):
        walk_part_node(gltf, buffers, nodes, child, world, base, parts)


def append_part(gltf, buffers, primitive, world, base, parts, mesh_name):
    """One triangle primitive -> own Mesh + original glTF material."""
    if primitive.get("mode", 4) != 4:
        raise RuntimeError("car loader expects triangle primitives")
    attributes = primitive["attributes"]
    positions = read_accessor(gltf, buffers, attributes["POSITION"], np.float32)
    count = len(positions)
    normals = read_accessor(gltf, buffers, attributes.get("NORMAL"), np.float32)
    uvs = read_accessor(gltf, buffers, attributes.get("TEXCOORD_0"), np.float32)
    if uvs is None:
        uvs = np.zeros((count, 2), dtype=np.float32)
    local_indices = read_indices(gltf, buffers, primitive, count)
    if normals is None:
        normals = compute_normals(positions, local_indices)

    vertices = np.zeros((count, FLOATS_PER_VERTEX), dtype=np.float32)
    vertices[:, 0:3] = transform_points(positions, world)
    vertices[:, 3:6] = transform_normals(normals, world)
    vertices[:, 6:8] = uvs
    mesh = Mesh(vertices, local_indices)
    mesh.bounds = mesh_bounds(vertices)

    materials = gltf.get("materials", [])
    material_index = primitive.get("material", 0)
    material = materials[material_index] if material_index < len(materials) else {}
    pbr = material.get("pbrMetallicRoughness", {})
    base_color = pbr.get("baseColorFactor", (1.0, 1.0, 1.0, 1.0))
    tint = tuple(float(v) for v in base_color[:3])
    part_name = material.get("name") or mesh_name or f"part_{len(parts)}"
    parts.append(CarPart(mesh=mesh,
                         surface=material_surface(gltf, base, primitive),
                         tint=tint, name=part_name))


def material_surface(gltf, base, primitive):
    """glTF PBR material -> project surface dict; original baseColor stays."""
    materials = gltf.get("materials", [])
    material_index = primitive.get("material", 0)
    material = materials[material_index] if material_index < len(materials) else {}
    pbr = material.get("pbrMetallicRoughness", {})

    albedo_path = texture_uri(gltf, base, pbr.get("baseColorTexture"))
    normal_path = texture_uri(gltf, base, material.get("normalTexture"))
    rough_path = texture_uri(gltf, base, pbr.get("metallicRoughnessTexture"))
    ao_path = texture_uri(gltf, base, material.get("occlusionTexture"))

    albedo = (load_texture(albedo_path, srgb=True)
              if albedo_path and os.path.exists(albedo_path)
              else make_flat_texture((1.0, 1.0, 1.0)))
    normal = (load_texture(normal_path, srgb=False)
              if normal_path and os.path.exists(normal_path)
              else make_flat_texture(FLAT_NORMAL))
    if rough_path and os.path.exists(rough_path):
        rough = load_texture(rough_path, srgb=False)
    else:
        roughness = float(pbr.get("roughnessFactor", 1.0))
        rough = make_flat_texture((roughness, roughness, roughness))
    ao = (load_texture(ao_path, srgb=False)
          if ao_path and os.path.exists(ao_path) else make_flat_texture((1.0, 1.0, 1.0)))

    emissive = material.get("emissiveFactor", (0.0, 0.0, 0.0))
    emissive_value = max((float(v) for v in emissive), default=0.0)
    textures = {"albedo": albedo, "normal": normal, "rough": rough, "ao": ao}
    return surface(textures, tint=(1.0, 1.0, 1.0), specular=1.0,
                   emissive=emissive_value)


def texture_uri(gltf, base, texture_info):
    """Resolve glTF image URI; embedded/data images are left as no texture."""
    if texture_info is None:
        return None
    source = gltf.get("textures", [])[texture_info["index"]].get("source")
    if source is None or source >= len(gltf.get("images", [])):
        return None
    image = gltf["images"][source]
    uri = image.get("uri")
    if not uri or uri.startswith("data:"):
        return None
    return os.path.normpath(str(Path(base) / uri))


def parts_bounds(parts):
    """Overall car-space bounds across every primitive."""
    minimums = np.asarray([part.mesh.bounds[0] for part in parts], dtype=np.float32)
    maximums = np.asarray([part.mesh.bounds[1] for part in parts], dtype=np.float32)
    return minimums.min(axis=0), maximums.max(axis=0)


def load_car_mesh(gltf_path):
    """Static glTF2 car -> merged Mesh; all meshes/primitives + node TRS."""
    gltf_path = Path(gltf_path)
    with open(gltf_path, "r", encoding="utf-8") as handle:
        gltf = json.load(handle)
    base = gltf_path.parent
    buffers = [read_buffer(gltf, base, i) for i in range(len(gltf.get("buffers", [])))]
    nodes = gltf.get("nodes", [])

    vertices_out = []
    indices_out = []
    for root in scene_roots(gltf):
        walk_node(gltf, buffers, nodes, root, math3d.identity(),
                  vertices_out, indices_out)

    if not vertices_out:
        raise RuntimeError(f"no triangle geometry in {gltf_path}")
    vertices = np.concatenate(vertices_out, axis=0).astype(np.float32)
    indices = np.concatenate(indices_out, axis=0).astype(np.uint32)
    mesh = Mesh(vertices, indices)
    mesh.bounds = mesh_bounds(vertices)
    return mesh


def scene_roots(gltf):
    """Root node indices from the active scene, or parent-less fallback."""
    nodes = gltf.get("nodes", [])
    scenes = gltf.get("scenes", [])
    if scenes:
        scene_index = gltf.get("scene", 0)
        return list(scenes[scene_index].get("nodes", []))
    children = {c for node in nodes for c in node.get("children", [])}
    return [i for i in range(len(nodes)) if i not in children]


def walk_node(gltf, buffers, nodes, index, parent, vertices_out, indices_out):
    """Depth-first node walk; index offset is current merged vertex count."""
    node = nodes[index]
    local = node_matrix(node)
    world = parent @ local

    if "mesh" in node:
        mesh = gltf["meshes"][node["mesh"]]
        for primitive in mesh["primitives"]:
            append_primitive(gltf, buffers, primitive, world,
                             vertices_out, indices_out, total_vertices(vertices_out))

    for child in node.get("children", []):
        walk_node(gltf, buffers, nodes, child, world,
                  vertices_out, indices_out)


def append_primitive(gltf, buffers, primitive, world, vertices_out, indices_out,
                     index_offset):
    """Append one triangles primitive transformed into world space."""
    if primitive.get("mode", 4) != 4:
        raise RuntimeError("car loader expects triangle primitives")
    attributes = primitive["attributes"]
    positions = read_accessor(gltf, buffers, attributes["POSITION"], np.float32)
    count = len(positions)
    normals = read_accessor(gltf, buffers, attributes.get("NORMAL"), np.float32)
    uvs = read_accessor(gltf, buffers, attributes.get("TEXCOORD_0"), np.float32)
    if uvs is None:
        uvs = np.zeros((count, 2), dtype=np.float32)

    local_indices = read_indices(gltf, buffers, primitive, count)
    if normals is None:
        normals = compute_normals(positions, local_indices)

    transformed_positions = transform_points(positions, world)
    transformed_normals = transform_normals(normals, world)

    vertices = np.zeros((count, FLOATS_PER_VERTEX), dtype=np.float32)
    vertices[:, 0:3] = transformed_positions
    vertices[:, 3:6] = transformed_normals
    vertices[:, 6:8] = uvs
    vertices_out.append(vertices)
    indices_out.append(local_indices.astype(np.uint32) + np.uint32(index_offset))


def read_indices(gltf, buffers, primitive, count):
    """glTF indices; missing indices mean non-indexed sequential triangles."""
    if "indices" not in primitive:
        return np.arange(count, dtype=np.uint32)
    accessor_index = primitive["indices"]
    dtype = COMPONENT[gltf["accessors"][accessor_index]["componentType"]]
    return read_accessor(gltf, buffers, accessor_index, dtype).reshape(-1).astype(np.uint32)


def read_accessor(gltf, buffers, index, dtype):
    """glTF accessor reader with byteStride + byteOffset, little-endian."""
    if index is None:
        return None
    accessor = gltf["accessors"][index]
    view = gltf["bufferViews"][accessor["bufferView"]]
    blob = buffers[view.get("buffer", 0)]
    dtype = np.dtype(dtype).newbyteorder("<")
    components = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}[accessor["type"]]
    count = accessor["count"]
    start = view.get("byteOffset", 0) + accessor.get("byteOffset", 0)
    stride = view.get("byteStride", dtype.itemsize * components)
    item_size = dtype.itemsize * components

    if stride == item_size:
        array = np.frombuffer(blob, dtype=dtype, count=count * components, offset=start)
        return array.reshape(count, components).copy()

    rows = [np.frombuffer(blob, dtype=dtype, count=components,
                          offset=start + i * stride) for i in range(count)]
    return np.asarray(rows, dtype=dtype).reshape(count, components).copy()


def read_buffer(gltf, base, index):
    """Separate `.bin` buffer; embedded data/glb buffers are intentionally out."""
    buffer = gltf["buffers"][index]
    uri = buffer.get("uri")
    if uri is None:
        raise ValueError("embedded buffers are not supported; export .gltf + .bin")
    if uri.startswith("data:"):
        raise ValueError("embedded data URI buffers are not supported; export .bin")
    with open(Path(base) / uri, "rb") as handle:
        return handle.read()


def node_matrix(node):
    """glTF node local matrix; matrix is column-major, TRS is T @ R @ S."""
    if "matrix" in node:
        return np.asarray(node["matrix"], dtype=np.float64).reshape(4, 4).T
    return math3d.compose_trs(
        node.get("translation", (0.0, 0.0, 0.0)),
        node.get("rotation", (0.0, 0.0, 0.0, 1.0)),
        node.get("scale", (1.0, 1.0, 1.0)),
    )


def transform_points(positions, matrix):
    """3xN-style transform through homogeneous w=1."""
    points = np.asarray(positions, dtype=np.float64)
    homogeneous = np.concatenate([points, np.ones((len(points), 1))], axis=1)
    transformed = homogeneous @ matrix.T
    return transformed[:, 0:3] / transformed[:, 3:4]


def transform_normals(normals, matrix):
    """Normal transform: inverse-transpose of upper 3x3."""
    normals = np.asarray(normals, dtype=np.float64)
    try:
        normal_matrix = np.linalg.inv(matrix[:3, :3]).T
    except np.linalg.LinAlgError:
        normal_matrix = np.identity(3)
    transformed = normals @ normal_matrix.T
    lengths = np.linalg.norm(transformed, axis=1)
    lengths[lengths < 1e-12] = 1.0
    return transformed / lengths[:, None]


def compute_normals(positions, indices):
    """Area-weighted vertex normals for primitives lacking NORMAL."""
    normals = np.zeros_like(positions, dtype=np.float64)
    triangles = np.asarray(indices, dtype=np.int64).reshape(-1, 3)
    for tri in triangles:
        a, b, c = positions[tri[0]], positions[tri[1]], positions[tri[2]]
        face = np.cross(b - a, c - a)
        normals[tri[0]] += face
        normals[tri[1]] += face
        normals[tri[2]] += face
    lengths = np.linalg.norm(normals, axis=1)
    lengths[lengths < 1e-12] = 1.0
    return (normals / lengths[:, None]).astype(np.float32)


def total_vertices(vertices_out):
    """Current merged vertex count, used as the next index offset."""
    return int(sum(len(vertices) for vertices in vertices_out))


def mesh_bounds(vertices):
    """(min,max) XYZ of merged interleaved vertices."""
    positions = np.asarray(vertices, dtype=np.float32).reshape(-1, FLOATS_PER_VERTEX)[:, 0:3]
    return positions.min(axis=0), positions.max(axis=0)


def car_parking_matrix(bounds, spot):
    """Fit one car into a bay: center XZ, ground Y, face parking yaw, scale."""
    minimum, maximum = bounds
    span = maximum - minimum
    x_span = float(span[0])
    z_span = float(span[2])
    length = max(x_span, z_span, 1e-6)
    width = max(min(x_span, z_span), 1e-6)
    height = max(float(span[1]), 1e-6)

    scale = min(CAR_TARGET_LENGTH / length,
                CAR_TARGET_WIDTH / width,
                CAR_TARGET_HEIGHT / height)
    alignment = 90.0 if x_span > z_span * CAR_XZ_LONG_THRESHOLD else 0.0
    center = (minimum + maximum) * 0.5
    spot_x, spot_z, spot_yaw = spot

    return (math3d.translation(spot_x, layout.Y_LAND + layout.PARKING_RAISE + CAR_CLEARANCE, spot_z)
            @ math3d.rotation_y(spot_yaw + alignment)
            @ math3d.scaling(scale, scale, scale)
            @ math3d.translation(-float(center[0]), -float(minimum[1]), -float(center[2])))
