"""The sky as a function of the sun's height.

There is no preset list: the sun travels a real equinox arc at 45 degrees
latitude, and every colour is looked up from its elevation. Sunrise, golden
hour, noon and night therefore arrive at the right hour on their own, and the
sky is one continuous curve instead of a fade between pictures.
"""

from dataclasses import dataclass, replace
from math import asin, cos, degrees, radians, sin


LATITUDE = radians(45.0)        # equinox, so the declination term is zero
MOON_COLOR = (0.74, 0.82, 1.00)


@dataclass(frozen=True)
class Palette:
    sky_top: tuple
    sky_horizon: tuple
    ambient: tuple
    sun_color: tuple
    sun_intensity: float
    moon_intensity: float
    star_intensity: float
    fog_density: float
    water_deep: tuple
    wave_strength: float


@dataclass(frozen=True)
class Atmosphere:
    palette: Palette
    sun_direction: tuple         # world direction pointing towards the sun
    moon_direction: tuple
    snow: float = 0.0            # 0..1 falling snow particles
    rain: float = 0.0            # 0..1 rain particles
    snow_cover: float = 0.0      # 0..1 accumulated snow cover
    rain_accum: float = 0.0      # 0..1 accumulated puddles and rain cloud


# One entry per "how high is the sun", in degrees. Night is deliberately very
# dark: the display gamma lifts a linear 0.012 to about 0.14, so the floodlights
# have something to stand against.
SKY = (
    (-90.0, Palette(
        sky_top=(0.002, 0.004, 0.012),
        sky_horizon=(0.008, 0.010, 0.020),
        ambient=(0.012, 0.015, 0.026),
        sun_color=(1.00, 0.52, 0.28),
        sun_intensity=0.00,
        moon_intensity=0.18,
        star_intensity=1.00,
        fog_density=0.00060,
        water_deep=(0.001, 0.002, 0.005),
        wave_strength=1.9,
    )),
    (-12.0, Palette(
        sky_top=(0.004, 0.007, 0.018),
        sky_horizon=(0.018, 0.020, 0.038),
        ambient=(0.014, 0.017, 0.030),
        sun_color=(1.00, 0.48, 0.26),
        sun_intensity=0.00,
        moon_intensity=0.16,
        star_intensity=0.60,
        fog_density=0.00070,
        water_deep=(0.002, 0.004, 0.009),
        wave_strength=1.8,
    )),
    (-4.0, Palette(
        sky_top=(0.025, 0.045, 0.110),
        sky_horizon=(0.220, 0.100, 0.090),
        ambient=(0.045, 0.045, 0.065),
        sun_color=(1.00, 0.38, 0.16),
        sun_intensity=0.10,
        moon_intensity=0.10,
        star_intensity=0.25,
        fog_density=0.00090,
        water_deep=(0.005, 0.008, 0.016),
        wave_strength=1.6,
    )),
    (0.0, Palette(
        sky_top=(0.055, 0.100, 0.280),
        sky_horizon=(0.860, 0.360, 0.140),
        ambient=(0.095, 0.080, 0.090),
        sun_color=(1.00, 0.42, 0.16),
        sun_intensity=0.55,
        moon_intensity=0.05,
        star_intensity=0.06,
        fog_density=0.00110,
        water_deep=(0.010, 0.016, 0.028),
        wave_strength=1.4,
    )),
    (6.0, Palette(
        sky_top=(0.095, 0.200, 0.500),
        sky_horizon=(0.940, 0.600, 0.340),
        ambient=(0.170, 0.160, 0.175),
        sun_color=(1.00, 0.64, 0.34),
        sun_intensity=1.00,
        moon_intensity=0.00,
        star_intensity=0.00,
        fog_density=0.00095,
        water_deep=(0.010, 0.040, 0.058),
        wave_strength=1.2,
    )),
    (18.0, Palette(
        sky_top=(0.115, 0.270, 0.660),
        sky_horizon=(0.780, 0.750, 0.720),
        ambient=(0.255, 0.265, 0.300),
        sun_color=(1.00, 0.84, 0.66),
        sun_intensity=1.40,
        moon_intensity=0.00,
        star_intensity=0.00,
        fog_density=0.00085,
        water_deep=(0.008, 0.052, 0.070),
        wave_strength=1.0,
    )),
    (40.0, Palette(
        sky_top=(0.090, 0.320, 0.820),
        sky_horizon=(0.620, 0.750, 0.920),
        ambient=(0.330, 0.370, 0.450),
        sun_color=(1.00, 0.97, 0.92),
        sun_intensity=1.60,
        moon_intensity=0.00,
        star_intensity=0.00,
        fog_density=0.00055,
        water_deep=(0.006, 0.070, 0.095),
        wave_strength=1.0,
    )),
    (90.0, Palette(
        sky_top=(0.090, 0.320, 0.820),
        sky_horizon=(0.600, 0.740, 0.910),
        ambient=(0.340, 0.380, 0.460),
        sun_color=(1.00, 0.99, 0.96),
        sun_intensity=1.65,
        moon_intensity=0.00,
        star_intensity=0.00,
        fog_density=0.00050,
        water_deep=(0.006, 0.075, 0.100),
        wave_strength=0.9,
    )),
)


def clamp(value, low, high):
    return max(low, min(high, value))


def smoothstep(t):
    t = clamp(t, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def mix(a, b, t):
    return a + (b - a) * t


def mix3(a, b, t):
    return tuple(mix(x, y, t) for x, y in zip(a, b))


def luma(color):
    return 0.2126 * color[0] + 0.7152 * color[1] + 0.0722 * color[2]


def sun_direction(hour):
    """Unit vector towards the sun at the given hour (0-24).

    Rises in the east (+X, inland), passes due south at noon, sets due west
    (-X, over the sea) — which puts the sunset straight out to sea.
    """
    hour_angle = radians((hour - 12.0) * 15.0)

    elevation = asin(clamp(cos(LATITUDE) * cos(hour_angle), -1.0, 1.0))
    heading = radians((hour - 6.0) * 15.0)      # east at 6, south at 12, west at 18

    horizontal = cos(elevation)
    return (cos(heading) * horizontal,
            sin(elevation),
            sin(heading) * horizontal)


def sun_elevation(hour):
    return degrees(asin(clamp(sun_direction(hour)[1], -1.0, 1.0)))


def moon_direction(hour):
    """Full moon opposite the sun: it rises as the sun sets and is up all night."""
    return sun_direction(hour + 12.0)


def blend_palette(low, high, t):
    return Palette(
        sky_top=mix3(low.sky_top, high.sky_top, t),
        sky_horizon=mix3(low.sky_horizon, high.sky_horizon, t),
        ambient=mix3(low.ambient, high.ambient, t),
        sun_color=mix3(low.sun_color, high.sun_color, t),
        sun_intensity=mix(low.sun_intensity, high.sun_intensity, t),
        moon_intensity=mix(low.moon_intensity, high.moon_intensity, t),
        star_intensity=mix(low.star_intensity, high.star_intensity, t),
        fog_density=mix(low.fog_density, high.fog_density, t),
        water_deep=mix3(low.water_deep, high.water_deep, t),
        wave_strength=mix(low.wave_strength, high.wave_strength, t),
    )


def palette_at(elevation):
    if elevation <= SKY[0][0]:
        return SKY[0][1]
    if elevation >= SKY[-1][0]:
        return SKY[-1][1]

    for (low_elevation, low), (high_elevation, high) in zip(SKY, SKY[1:]):
        if low_elevation <= elevation <= high_elevation:
            span = high_elevation - low_elevation
            return blend_palette(low, high, smoothstep((elevation - low_elevation) / span))

    return SKY[-1][1]


def atmosphere_at(hour):
    """Everything the shaders need for a given clock hour."""
    elevation = sun_elevation(hour)
    return Atmosphere(
        palette=palette_at(elevation),
        sun_direction=sun_direction(hour),
        moon_direction=moon_direction(hour),
    )


def overcast_palette(palette):
    """The cloudy-snow version of a palette, scaled to how dark it is.

    A snowstorm at noon is bright grey; the same storm at midnight is a
    barely-there blue-grey. Tying the grey to the ambient light keeps that
    relationship automatic instead of needing a variant per hour.
    """
    level = clamp(luma(palette.ambient) * 2.2, 0.06, 1.0)

    return Palette(
        sky_top=(level * 0.56, level * 0.59, level * 0.63),
        sky_horizon=(level * 0.74, level * 0.77, level * 0.80),
        ambient=(level * 0.42, level * 0.44, level * 0.47),
        sun_color=mix3(palette.sun_color, (0.85, 0.88, 0.95), 0.6),
        sun_intensity=palette.sun_intensity * 0.22,
        moon_intensity=palette.moon_intensity * 0.40,
        star_intensity=0.0,
        fog_density=max(palette.fog_density, 0.0016),
        water_deep=mix3(palette.water_deep, (0.050, 0.060, 0.070), 0.5),
        wave_strength=1.2,
    )


def rain_palette(palette):
    """Rain cloud is darker and bluer than snow cloud, and never white.

    The ground has no snow cover during rain, so this palette only changes the
    sky and the light. That keeps the paving dark and wet instead of bleaching.
    """
    level = clamp(luma(palette.ambient) * 1.6, 0.05, 1.0)

    return Palette(
        sky_top=(level * 0.36, level * 0.39, level * 0.46),
        sky_horizon=(level * 0.52, level * 0.56, level * 0.63),
        ambient=(level * 0.36, level * 0.39, level * 0.45),
        sun_color=mix3(palette.sun_color, (0.70, 0.76, 0.88), 0.7),
        sun_intensity=palette.sun_intensity * 0.10,
        moon_intensity=palette.moon_intensity * 0.35,
        star_intensity=0.0,
        fog_density=max(palette.fog_density, 0.0022),
        water_deep=mix3(palette.water_deep, (0.020, 0.030, 0.040), 0.6),
        wave_strength=2.4,
    )


def with_weather(atmosphere, snow, rain, snow_cover=None, rain_accum=None):
    """Blend the clear sky towards snow or rain and report accumulation too.

    Snow and rain are toggled exclusively, but their fades may overlap for a
    second. `snow_cover` and `rain_accum` are slower, separate accumulation.
    """
    palette = atmosphere.palette

    if snow > 0.001:
        palette = blend_palette(palette, overcast_palette(palette),
                                smoothstep(snow))
    if rain > 0.001:
        palette = blend_palette(palette, rain_palette(palette),
                                smoothstep(rain))

    return replace(
        atmosphere, palette=palette, snow=snow, rain=rain,
        snow_cover=snow if snow_cover is None else snow_cover,
        rain_accum=rain if rain_accum is None else rain_accum,
    )


def body_visibility(direction):
    """Mirrors body_visibility() in common.glsl, for debug output."""
    return smoothstep((direction[1] + 0.10) / 0.12)


def shallow_water_color(palette):
    """Sunlit turquoise over sand, darkening with the sky around it."""
    level = clamp(luma(palette.ambient) * 1.9
                  + luma(palette.sky_horizon) * 0.15, 0.02, 1.25)
    return (0.028 * level, 0.220 * level, 0.215 * level)


def flake_color(atmosphere):
    """Flakes are white but they only reflect the light that is around."""
    brightness = clamp(0.30 + luma(atmosphere.palette.ambient) * 1.6, 0.30, 1.0)
    return (0.95 * brightness, 0.97 * brightness, 1.00 * brightness)


def rain_color(atmosphere):
    """Streaks are grey-blue water, lit by whatever light is around.

    Deliberately dimmer than snow: rain should read as a veil, not as white
    paint thrown over the ground.
    """
    brightness = clamp(0.20 + luma(atmosphere.palette.ambient) * 0.9, 0.20, 0.60)
    return (0.62 * brightness, 0.70 * brightness, 0.82 * brightness)


def floodlight_power(atmosphere):
    """How hard the stadium lights are working: 0 by day, 1 after dusk."""
    return smoothstep((0.13 - luma(atmosphere.palette.ambient)) / 0.06)


def apply_sky_lighting(program, atmosphere):
    """The light and sky uniforms every lit surface program needs."""
    palette = atmosphere.palette

    program.set_vec3("u_sky_top", palette.sky_top)
    program.set_vec3("u_sky_horizon", palette.sky_horizon)
    program.set_vec3("u_ambient", palette.ambient)

    program.set_vec3("u_sun_dir", atmosphere.sun_direction)
    program.set_vec3("u_sun_color", palette.sun_color)
    program.set_float("u_sun_intensity", palette.sun_intensity)
    program.set_vec3("u_moon_dir", atmosphere.moon_direction)
    program.set_vec3("u_moon_color", MOON_COLOR)
    program.set_float("u_moon_intensity", palette.moon_intensity)
    program.set_float("u_star_intensity", palette.star_intensity)
    program.set_float("u_lamp_power", floodlight_power(atmosphere))

    # Fog matches the horizon, so distant ground dissolves into the sky.
    program.set_vec3("u_fog_color", palette.sky_horizon)
    program.set_float("u_fog_density", palette.fog_density)


def apply_atmosphere(program, atmosphere):
    """Push one atmosphere into an opaque shader program."""
    apply_sky_lighting(program, atmosphere)
    palette = atmosphere.palette
    program.set_vec3("u_water_deep", palette.water_deep)
    program.set_vec3("u_water_shallow", shallow_water_color(palette))
    program.set_float("u_wave_strength", palette.wave_strength)
    program.set_float("u_snow", atmosphere.snow_cover)
    program.set_float("u_rain", atmosphere.rain_accum)
    program.set_float("u_shore_x", 165.0)


def apply_glass_atmosphere(program, atmosphere):
    """The glass program needs the sky and lights, but no water or snow."""
    apply_sky_lighting(program, atmosphere)
