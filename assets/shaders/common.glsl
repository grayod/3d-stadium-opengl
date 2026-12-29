// Shared by every program. Injected right after the #version line.

uniform vec3  u_sky_top;
uniform vec3  u_sky_horizon;
uniform vec3  u_ambient;        // light on surfaces the key light cannot reach

uniform vec3  u_sun_dir;        // towards the sun
uniform vec3  u_sun_color;
uniform float u_sun_intensity;
uniform vec3  u_moon_dir;       // towards the moon
uniform vec3  u_moon_color;
uniform float u_moon_intensity;
uniform float u_star_intensity;
uniform float u_sky_time;       // seconds, drives the aurora drift

uniform vec3  u_fog_color;
uniform float u_fog_density;

uniform vec3  u_cam_pos;

float hash31(vec3 p) {
    p = fract(p * 0.3183099 + vec3(0.71, 0.113, 0.419));
    p *= 17.0;
    return fract(p.x * p.y * p.z * (p.x + p.y + p.z));
}

// Stars live on a spherical grid, so they stay put as the camera turns and
// stay fixed relative to the sky instead of swimming with the view.
vec3 star_field(vec3 dir) {
    if (u_star_intensity <= 0.001) {
        return vec3(0.0);
    }

    vec3 color = vec3(0.0);
    // Two layers: sparse bright stars over a fine faint dust.
    for (int layer = 0; layer < 2; ++layer) {
        float scale = (layer == 0) ? 160.0 : 280.0;
        float threshold = (layer == 0) ? 0.989 : 0.997;
        float size = (layer == 0) ? 0.30 : 0.22;
        float gain = (layer == 0) ? 1.0 : 0.45;

        vec3 p = dir * scale;
        vec3 cell = floor(p);
        float h = hash31(cell + float(layer) * 37.0);
        float star = smoothstep(threshold, 1.0, h);
        if (star > 0.0) {
            vec3 offset = fract(p) - 0.5;
            star *= smoothstep(size, 0.0, length(offset));
            star *= smoothstep(-0.02, 0.10, dir.y);       // nothing under ground
            star *= 0.55 + 0.45 * hash31(cell + 11.0);    // varied brightness
            vec3 tint = mix(vec3(0.75, 0.82, 1.00), vec3(1.00, 0.92, 0.80),
                            hash31(cell + 5.0));
            color += tint * (star * gain);
        }
    }
    return color * u_star_intensity;
}

// How strongly a body lights the world: full above the horizon, nothing below.
// Sun and moon share this so twilight is a fade, never a switch.
float body_visibility(vec3 direction) {
    return smoothstep(-0.10, 0.02, direction.y);
}

// ---------------------------------------------------------------- the moon
// A real moon look: a cratered rock disc lit from the actual sun direction,
// so its phase follows the sky for free (full when opposite the sun, a
// crescent when close to it).
float moon_hash(vec2 p) {
    return fract(sin(dot(p, vec2(127.1, 311.7))) * 43758.5453);
}

float moon_noise(vec2 p) {
    vec2 cell = floor(p), f = fract(p);
    f = f * f * (3.0 - 2.0 * f);
    return mix(mix(moon_hash(cell), moon_hash(cell + vec2(1.0, 0.0)), f.x),
               mix(moon_hash(cell + vec2(0.0, 1.0)),
                   moon_hash(cell + vec2(1.0, 1.0)), f.x), f.y);
}

float moon_fbm(vec2 p) {
    float total = 0.0;
    float amplitude = 0.5;
    for (int i = 0; i < 4; ++i) {
        total += moon_noise(p) * amplitude;
        p = p * 2.03 + 17.0;
        amplitude *= 0.5;
    }
    return total;
}

vec3 moon_disc(vec3 direction) {
    const float RADIUS = 0.0173;            // angular radius of the disc
    vec3 to_moon = normalize(u_moon_dir);
    if (dot(direction, to_moon) < 0.9995) {
        return vec3(0.0);
    }

    vec3 helper = abs(to_moon.y) > 0.98 ? vec3(0.0, 0.0, 1.0) : vec3(0.0, 1.0, 0.0);
    vec3 right = normalize(cross(to_moon, helper));
    vec3 up = cross(right, to_moon);
    vec2 p = vec2(dot(direction, right), dot(direction, up)) / RADIUS;
    float r2 = dot(p, p);
    if (r2 > 1.0) {
        return vec3(0.0);
    }

    // Fake hemisphere normal of the moon surface, facing the viewer.
    vec3 normal = normalize(p.x * right + p.y * up - sqrt(1.0 - r2) * to_moon);

    // Grey rock, darker maria, brighter crater rims.
    float maria = smoothstep(0.42, 0.62, moon_fbm(p * 2.1 + 5.0));
    float craters = moon_fbm(p * 7.0 + 31.0);
    float albedo = 0.62 - 0.26 * maria + 0.22 * smoothstep(0.55, 0.80, craters);

    // Lit by the real sun direction -> the phase comes out automatically.
    float sunlight = max(dot(normal, normalize(u_sun_dir)), 0.0);
    float edge = 1.0 - smoothstep(0.96, 1.0, r2);
    vec3 rock = vec3(0.84, 0.87, 0.95);     // cool grey, unlike the warm sun
    return rock * albedo * (0.04 + sunlight * 1.5) * edge;
}

// ---------------------------------------------------------------- aurora
// A curtain of light made only of maths: the sky dome is projected onto a
// plane, two noise-warped bands drift across it, and the colour runs from
// green at the base to violet at the top. It shares the stars' visibility, so
// daylight and bad weather hide it for free.
vec3 aurora(vec3 direction) {
    vec3 dir = normalize(direction);
    float night = (1.0 - body_visibility(u_sun_dir))
                * clamp(u_star_intensity, 0.0, 1.0);
    if (night < 0.01 || dir.y < 0.02) {
        return vec3(0.0);
    }

    // Dome -> ground plane: the curtains are vertical sheets, so the pattern
    // lives on the plane below and is stretched by the height of the view ray.
    vec2 p = dir.xz / (dir.y + 0.30);
    float drift = u_sky_time * 0.06;

    float warp = moon_fbm(p * 1.4 + vec2(drift, -drift * 0.6));
    float band_a = sin(p.x * 2.2 + warp * 5.0 + drift * 2.0);
    float band_b = sin(p.x * 3.7 - warp * 3.0 - p.y * 1.3 - drift * 1.4);

    float curtain = smoothstep(0.35, 1.0, band_a) * 0.9
                  + smoothstep(0.55, 1.0, band_b) * 0.5;

    float height = smoothstep(0.03, 0.30, dir.y)
                 * (1.0 - smoothstep(0.65, 1.00, dir.y));

    vec3 low  = vec3(0.10, 0.95, 0.45);      // green base
    vec3 high = vec3(0.42, 0.16, 0.85);      // violet top
    vec3 colour = mix(low, high, smoothstep(0.25, 0.85, dir.y));

    return colour * (curtain * height * night * 0.30);
}

vec3 sky_color(vec3 direction) {
    vec3 dir = normalize(direction);

    float height = clamp(dir.y, 0.0, 1.0);
    vec3 color = mix(u_sky_horizon, u_sky_top, pow(height, 0.30));

    float sun_visibility = body_visibility(u_sun_dir);
    float sun = max(dot(dir, u_sun_dir), 0.0);
    color += u_sun_color * pow(sun, 128.0) * 0.30 * sun_visibility;                 // glow
    // Limb darkening: the sun disc is brighter in the middle than at the rim.
    float sun_edge = sqrt(max(0.0, 1.0 - sun * sun));
    float sun_limb = 1.0 - 0.45 * clamp(sun_edge / 0.035, 0.0, 1.0);
    color += u_sun_color * smoothstep(0.99940, 0.99975, sun)
             * 8.0 * sun_limb * sun_visibility;                                     // disc

    float moon_visibility = body_visibility(u_moon_dir);
    float moon = max(dot(dir, u_moon_dir), 0.0);
    color += u_moon_color * pow(moon, 900.0) * 0.10 * moon_visibility;              // halo
    color += moon_disc(dir) * moon_visibility;                                      // cratered disc

    color += star_field(dir);
    color += aurora(dir);
    return color;
}

// A cheap stand-in for sky_color, for reflections only. The full sky adds the
// sun and moon discs and a star hash; none of that survives being multiplied
// by a dim Fresnel term, but on a weak GPU those transcendentals are paid on
// every lit pixel of the screen.
vec3 sky_reflection(vec3 direction) {
    vec3 dir = normalize(direction);
    float height = clamp(dir.y, 0.0, 1.0);
    vec3 color = mix(u_sky_horizon, u_sky_top, pow(height, 0.30));
    float sun = max(dot(dir, u_sun_dir), 0.0);
    color += u_sun_color * pow(sun, 64.0) * 0.30 * body_visibility(u_sun_dir);
    return color;
}

vec3 apply_fog(vec3 color, vec3 world_position) {
    float to_camera = length(world_position - u_cam_pos);
    float amount = 1.0 - exp(-pow(to_camera * u_fog_density, 2.0));
    return mix(color, u_fog_color, clamp(amount, 0.0, 1.0));
}

// The framebuffer is plain 8-bit, so encode to sRGB ourselves.
vec3 to_display(vec3 linear_color) {
    vec3 c = max(linear_color, vec3(0.0));
    // The tuned gamma curve for everything up to white, with a gentle
    // shoulder only above 1 so highlights roll off instead of clipping.
    c = c / (1.0 + max(c - vec3(1.0), vec3(0.0)) * 0.55);
    return pow(clamp(c, vec3(0.0), vec3(1.0)), vec3(1.0 / 2.2));
}
