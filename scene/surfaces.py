"""Which textures and tuning each visible material uses."""

import os
from math import cos, pi, sin

from PIL import Image, ImageDraw

from gfx.model import load_gltf_mesh
from gfx.paths import asset_path
from gfx.texture import (load_gltf_texture_set, load_image_texture, load_texture,
                         load_texture_set, make_flat_texture)
from gfx.paths import asset_path

FLAT_NORMAL = (0.5, 0.5, 1.0)
FLAT_ROUGH = (0.65, 0.65, 0.65)
METAL_ROUGH = (0.28, 0.28, 0.28)
ALUMINIUM_ROUGH = (0.34, 0.34, 0.34)
GLASS_ROUGH = (0.06, 0.06, 0.06)


def surface(textures, tint=(1.0, 1.0, 1.0), specular=1.0,
            stripes=0.0, stripe_scale=8.5, emissive=0.0,
            opacity=0.0, reflect=0.0, blend=False):
    return {
        "albedo": textures["albedo"],
        "normal": textures["normal"],
        "rough": textures["rough"],
        "tint": tint,
        "specular": specular,
        "stripes": stripes,
        "stripe_scale": stripe_scale,
        "emissive": emissive,
        "opacity": opacity,
        "reflect": reflect,
        "blend": blend,
        "ao": textures["ao"],
    }


def make_blank(normal=FLAT_NORMAL, rough=FLAT_ROUGH):
    return {
        "albedo": make_flat_texture((1.0, 1.0, 1.0)),
        "normal": make_flat_texture(normal),
        "rough": make_flat_texture(rough),
        "ao": make_flat_texture((1.0, 1.0, 1.0)),
    }


def load_manchester_united_surface():
    """Optional licensed crest texture; falls back to plain paint if absent."""
    candidates = (
        asset_path("textures", "manchester_united.png"),
        asset_path("textures", "manchester_united.jpg"),
        asset_path("textures", "manchester_united.jpeg"),
        asset_path("logos", "manchester_united.png"),
        asset_path("logos", "manchester_united.jpg"),
    )
    for path in candidates:
        if os.path.exists(path):
            textures = {
                "albedo": load_texture(path, srgb=True, alpha=True),
                "normal": make_flat_texture(FLAT_NORMAL),
                "rough": make_flat_texture(FLAT_ROUGH),
                "ao": make_flat_texture((1.0, 1.0, 1.0)),
            }
            return surface(textures, tint=(1.0, 1.0, 1.0), specular=0.35,
                           blend=True)
    return surface(make_blank(), tint=(0.92, 0.92, 0.90), specular=0.2)


def load_chair_surface(resolution="2k"):
    """SchoolChair_01 normal/roughness maps on a plain plastic shell.

    The downloaded diffuse is dark blue plastic. Keeping it would make every
    tint darker instead of white or red, so the albedo is flat white and the
    per-mesh tint decides the seat colour.
    """
    chair_dir = asset_path("models", "seats", f"SchoolChair_01_{resolution}")
    chair = load_gltf_mesh(os.path.join(chair_dir,
                                        f"SchoolChair_01_{resolution}.gltf"))
    rough_path = chair.metallic_roughness or ""
    textures = {
        "albedo": make_flat_texture((1.0, 1.0, 1.0)),
        "normal": load_texture(chair.normal, srgb=False),
        "rough": load_texture(rough_path, srgb=False),
        "ao": load_texture(rough_path, srgb=False),
    }
    return surface(textures, tint=(1.0, 1.0, 1.0), specular=0.8)


def sakura_surface(image_name, roughness, specular, blend=False):
    """One material of the downloaded sakura tree (CC-BY-4.0, Jogoss).

    The blossom texture has an alpha channel: the material is BLEND in the
    glTF, so the leaves keep their alpha and are drawn in the blended pass.
    """
    textures = {
        "albedo": load_texture(asset_path(
            "models", "sakura_tree", "textures", image_name), srgb=True,
            alpha=blend),
        "normal": make_flat_texture(FLAT_NORMAL),
        "rough": make_flat_texture((roughness, roughness, roughness)),
        "ao": make_flat_texture((1.0, 1.0, 1.0)),
    }
    return surface(textures, specular=specular, blend=blend)


def character_surface(albedo, normal):
    """One skinned material: Mixamo diffuse + normal, flat rough/AO."""
    textures = {
        "albedo": (load_texture(albedo, srgb=True) if albedo
                   else make_flat_texture((0.8, 0.8, 0.8))),
        "normal": (load_texture(normal, srgb=False) if normal
                   else make_flat_texture(FLAT_NORMAL)),
        "rough": make_flat_texture(FLAT_ROUGH),
        "ao": make_flat_texture((1.0, 1.0, 1.0)),
    }
    return surface(textures, specular=0.35)


def load_ball_surface():
    """Procedural black patches on white, so the ball needs no texture file."""
    image = Image.new("RGB", (256, 128), (238, 238, 232))
    draw = ImageDraw.Draw(image)
    for center_x, center_y, radius in ((32, 64, 20), (96, 30, 17), (96, 98, 17),
                                      (160, 64, 20), (224, 30, 17),
                                      (224, 98, 17)):
        points = []
        for corner in range(5):
            angle = -pi * 0.5 + corner * 2.0 * pi / 5.0
            points.append((center_x + radius * cos(angle),
                           center_y + radius * sin(angle)))
        draw.polygon(points, fill=(24, 24, 26))

    textures = {
        "albedo": load_image_texture(image, srgb=True),
        "normal": make_flat_texture(FLAT_NORMAL),
        "rough": make_flat_texture((0.5, 0.5, 0.5)),
        "ao": make_flat_texture((1.0, 1.0, 1.0)),
    }
    return surface(textures, specular=0.6)


def load_surfaces():
    """Load the texture sets and describe every material in the scene."""
    grass = load_texture_set("grass")
    paving = load_gltf_texture_set(asset_path(
        "textures", "herringbone_concrete_tile_03_1k",
        "herringbone_concrete_tile_03_1k.gltf"))
    concrete = load_texture_set("concrete")
    asphalt = load_texture_set("asphalt")
    sand = load_texture_set("sand")

    blank = make_blank()
    metal = make_blank(rough=METAL_ROUGH)
    aluminium = make_blank(rough=ALUMINIUM_ROUGH)
    glass = make_blank(rough=GLASS_ROUGH)

    return {
        # mown stripes come from the shader, not from the texture
        "grass": surface(grass, specular=0.5, stripes=1.0, stripe_scale=8.5),
        "paving": surface(paving, specular=0.8),
        "concrete": surface(concrete, specular=0.6),
        "asphalt": surface(asphalt, specular=0.5),
        "marking": surface(blank, tint=(0.92, 0.92, 0.90), specular=0.4),
        "manchester_united": load_manchester_united_surface(),

        # world + sea floor: real sand, kept a little dark so it does not
        # bleach white under the noon sun through only a few metres of water
        "sea_floor": surface(sand, tint=(0.62, 0.56, 0.45), specular=0.18),

        # downloaded school chair instead of a blue block seat
        "seat": load_chair_surface("2k"),
        "car": surface(make_blank(rough=METAL_ROUGH), tint=(0.72, 0.74, 0.76),
                       specular=0.9),
        "steel": surface(metal, tint=(0.58, 0.61, 0.66), specular=1.0),
        "lamp": surface(metal, tint=(1.00, 0.98, 0.90), specular=1.0, emissive=1.0),
        # street/parking lamps: warm sodium yellow, unlike the white floodlights
        "street_lamp": surface(metal, tint=(1.00, 0.80, 0.34), specular=1.0,
                               emissive=1.0),
        "goal": surface(blank, tint=(0.95, 0.95, 0.95), specular=0.6),
        "net": surface(blank, tint=(0.82, 0.85, 0.88), specular=0.15),
        "fish": surface(blank, tint=(0.35, 0.55, 0.72), specular=0.8),
        "board": surface(concrete, tint=(0.16, 0.20, 0.34), specular=0.9),
        "banner": surface(blank, tint=(0.62, 0.07, 0.09), specular=0.35),
        "sakura_bark": sakura_surface("bark_baseColor.png", 0.94, 0.25),
        "sakura_leaves": sakura_surface("sakura_baseColor.png", 0.92, 0.35,
                                        blend=True),

        # the glass envelope
        "glass": surface(glass, tint=(0.52, 0.70, 0.76), specular=1.0,
                         opacity=0.14, reflect=0.90),
        "mullion": surface(aluminium, tint=(0.80, 0.82, 0.85), specular=1.0),
        "railing": surface(metal, tint=(0.30, 0.34, 0.39), specular=1.0),

        # match props: the football
        "ball": load_ball_surface(),
    }
