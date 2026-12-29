#version 330 core

in vec3 v_world;
in vec3 v_normal;
in vec2 v_uv;

out vec4 frag_color;

uniform float u_time;
uniform vec3  u_water_deep;
uniform vec3  u_water_shallow;
uniform float u_wave_strength;
uniform float u_shore_x;
uniform float u_underwater;
uniform float u_rain;
uniform float u_lamp_power;
uniform sampler2D u_sand_tex;

// Shared with scene/bathymetry.py: shallow near land, deeper farther out.
const float SEA_LEVEL = -1.8;
const float SHALLOW_DEPTH = 6.5;
const float DEEP_DEPTH = 80.0;
const float SHALLOW_MARGIN = 30.0;
const float DEEP_DISTANCE = 900.0;
const float ISLAND_RADIUS = 106.0;
const float SHORE_X = 165.0;
const float DECK_HALF_X = 106.0;
const float DECK_HALF_Z = 122.0;
const float DECK_ROUNDNESS = 6.0;

float smoothstep01(float t) {
    t = clamp(t, 0.0, 1.0);
    return t * t * (3.0 - 2.0 * t);
}

float superellipse_factor(vec2 p) {
    return pow(pow(abs(p.x / DECK_HALF_X), DECK_ROUNDNESS)
             + pow(abs(p.y / DECK_HALF_Z), DECK_ROUNDNESS),
               1.0 / DECK_ROUNDNESS);
}

// Exact same bathymetry as scene/bathymetry.py. The water shader uses it to
// ray-trace a refracted look at the sand, not just to choose an opacity.
float sea_floor_height(vec2 p) {
    if (p.x >= SHORE_X) {
        return SEA_LEVEL;
    }
    float island_gap = max(0.0, superellipse_factor(p) - 1.0) * ISLAND_RADIUS;
    float shore_gap = max(0.0, SHORE_X - p.x);
    float land_gap = min(island_gap, shore_gap);
    float t = smoothstep01((land_gap - SHALLOW_MARGIN)
                         / (DEEP_DISTANCE - SHALLOW_MARGIN));
    float depth = SHALLOW_DEPTH + (DEEP_DEPTH - SHALLOW_DEPTH) * t;
    return SEA_LEVEL - depth;
}

// Four travelling swells; the analytic slope gives the normal, so the water
// needs neither vertices nor a normal map. Small ripples are added near the
// camera, where they actually resolve instead of aliasing into noise.
vec3 wave_normal(vec2 point, float time, out float steepness) {
    vec2  directions[4]  = vec2[4](vec2( 1.0,  0.3),
                                   vec2(-0.5,  1.0),
                                   vec2( 0.8, -0.6),
                                   vec2(-0.2, -1.0));
    float wavelengths[4] = float[4](61.0, 27.0, 11.0, 4.5);
    float amplitudes[4]  = float[4](0.55, 0.28, 0.10, 0.035);
    float speeds[4]      = float[4](0.55, 0.85, 1.30, 2.10);

    float distance = length(point - u_cam_pos.xz);
    float short_fade = 1.0 - smoothstep(60.0, 350.0, distance);

    vec2 slope = vec2(0.0);
    for (int i = 0; i < 4; ++i) {
        vec2 direction = normalize(directions[i]);
        float k = 6.2831853 / wavelengths[i];
        float wobble = sin(point.x * 0.13 + point.y * 0.17 + time * 0.20)
                     * (i > 1 ? 0.9 : 0.25);
        float phase = dot(direction, point) * k + time * speeds[i] * k + wobble;
        float fade = (i > 1) ? short_fade : 1.0;
        slope += direction * (amplitudes[i] * k * cos(phase) * fade);
    }

    vec3 normal = normalize(vec3(-slope.x * u_wave_strength,
                                  1.0,
                                 -slope.y * u_wave_strength));
    steepness = length(slope) * u_wave_strength;

    float detail = 1.0 - smoothstep(40.0, 180.0, distance);
    vec2 fine = vec2(
        sin(point.x * 2.70 + time * 3.1 + sin(point.y * 1.9 + time * 1.7)),
        cos(point.y * 3.10 - time * 2.7 + cos(point.x * 1.7 - time * 1.3))
    );
    normal = normalize(normal + vec3(fine.x, 0.0, fine.y) * 0.045 * detail);

    // Rain stipples the surface instead of letting it stay glassy.
    vec2 drop = vec2(sin(point.x * 5.3 + time * 11.0),
                     cos(point.y * 5.7 - time * 9.0));
    normal = normalize(normal + vec3(drop.x, 0.0, drop.y)
                             * 0.035 * u_rain * detail);

    return normal;
}

// Mirror glint of one body on the wave facets.
float glitter(vec3 normal, vec3 view, vec3 body_dir, float sharpness) {
    vec3 halfway = normalize(body_dir + view);
    return pow(max(dot(normal, halfway), 0.0), sharpness);
}

// Caustics: three warped sine sheets, sharpened into thin bright filaments.
// The low-frequency warp is what stops it reading as a plaid grid.
float caustics(vec2 p, float time) {
    vec2 q = p + 1.7 * vec2(sin(p.y * 0.23 + time * 0.17),
                            cos(p.x * 0.19 - time * 0.21));
    float a = sin(q.x * 0.90 + time * 0.55);
    float b = sin(q.y * 1.20 + q.x * 0.33 - time * 0.47);
    float c = sin((q.x + q.y) * 0.61 + time * 0.31);
    return pow(1.0 - abs(a * b * c), 7.0);
}

// Ray-traced reflection of the stadium itself. The glass envelope is close
// enough to a rounded box that one ray/AABB test is convincing once the wave
// normals bends the image; without it the water would only ever show sky.
vec4 stadium_reflection(vec3 origin, vec3 direction) {
    vec3 low  = vec3(-88.0, -0.5, -104.0);
    vec3 high = vec3( 88.0, 31.0,  104.0);
    vec3 inverse = 1.0 / direction;
    vec3 near = (low - origin) * inverse;
    vec3 far  = (high - origin) * inverse;
    vec3 enter = min(near, far);
    vec3 leave = max(near, far);

    float t_enter = max(max(enter.x, enter.y), enter.z);
    float t_exit  = min(min(leave.x, leave.y), leave.z);
    if (t_enter <= 0.0 || t_enter >= t_exit) {
        return vec4(0.0);
    }

    vec3 hit = origin + direction * t_enter;
    vec3 glass = mix(sky_reflection(direction), vec3(0.018, 0.045, 0.055), 0.58);

    // Faint mullions and floor bands in the reflected facade; they fade out
    // with distance before they can alias into sparkling noise.
    float detail = 1.0 - smoothstep(45.0, 260.0, t_enter);
    float ribs = 0.82 + 0.18 * smoothstep(0.55, 1.0,
                   abs(sin((hit.x + hit.z) * 2.1)));
    float bands = 0.90 + 0.10 * sin(hit.y * 2.4);
    glass *= mix(1.0, ribs * bands, detail * 0.75);

    // The roof is solid, and the lamp banks glow along its edge after dusk.
    glass = mix(glass, mix(glass * 0.35, vec3(0.10, 0.12, 0.13), 0.55),
                smoothstep(22.5, 24.0, hit.y));
    glass += vec3(0.80, 0.90, 1.00) * u_lamp_power
           * smoothstep(19.0, 23.0, hit.y) * 0.30;

    return vec4(glass, 1.0);
}

// Night floodlights reflecting on the water: one glint per tower.
vec3 floodlight_reflection(vec3 normal, vec3 view, float power) {
    if (power <= 0.01) {
        return vec3(0.0);
    }

    vec3 towers[4] = vec3[4](vec3(-40.0, 36.5, -112.0),
                             vec3( 40.0, 36.5, -112.0),
                             vec3(-40.0, 36.5,  112.0),
                             vec3( 40.0, 36.5,  112.0));
    vec3 light = vec3(0.0);
    for (int i = 0; i < 4; ++i) {
        vec3 to_light = towers[i] - v_world;
        float distance2 = dot(to_light, to_light);
        float glint = glitter(normal, view, normalize(to_light), 340.0);
        light += vec3(0.80, 0.91, 1.00) * glint
               * power / (1.0 + distance2 * 0.00016);
    }
    return light * 2.1;
}

void main() {
    float steepness;
    vec3 normal = wave_normal(v_world.xz, u_time, steepness);
    vec3 view = normalize(u_cam_pos - v_world);

    // Schlick: 2% face-on, almost a mirror at a grazing angle.
    float facing = max(dot(normal, view), 0.0);
    float fresnel = 0.02 + 0.98 * pow(1.0 - facing, 5.0);
    fresnel = clamp(fresnel, 0.02, 0.92);

    vec3 reflected = reflect(-view, normal);
    reflected.y = max(reflected.y, 0.015);
    vec3 sky = sky_reflection(reflected);

    float depth = max(SEA_LEVEL - sea_floor_height(v_world.xz), 0.0);
    float distance = length(v_world.xz - u_cam_pos.xz);

    // The sea bed, seen through the water: sand sampled where the refracted
    // ray would land (the surface is nearly flat, so world XZ is enough).
    vec3 sand = texture(u_sand_tex, v_world.xz / 7.5).rgb;
    sand *= vec3(0.82, 0.74, 0.58);

    float sun_power = u_sun_intensity * body_visibility(u_sun_dir);
    float moon_power = u_moon_intensity * body_visibility(u_moon_dir);
    float day = clamp(sun_power + moon_power * 0.35 + u_lamp_power * 0.25,
                      0.0, 1.6);

    // Shallow water keeps red out first, which is what makes clear sea green.
    vec3 extinction = vec3(0.42, 0.125, 0.080);
    vec3 through = exp(-depth * extinction);
    float floor_visibility = exp(-depth * 0.13);

    float caustic = caustics(v_world.xz, u_time);
    caustic *= (1.0 - smoothstep(15.0, 90.0, distance))
             * smoothstep(0.3, 2.0, sun_power);
    vec3 floor_color = sand * (0.55 + 0.65 * day + caustic * 0.65) * through;

    // Water body: turquoise in the shallows, the palette's deep blue outside.
    // Slow patches keep a big flat shelf from reading as one painted colour.
    float patch = 0.5 + 0.5 * sin(v_world.x * 0.045
                        + sin(v_world.z * 0.031 + u_time * 0.02));
    vec3 scatter = mix(u_water_shallow, u_water_deep,
                       smoothstep(3.0, 28.0, depth));
    scatter *= (0.50 + 0.52 * sun_power + 0.35 * moon_power)
             * (0.86 + 0.28 * patch);
    scatter += u_water_shallow * u_lamp_power * 0.18;

    vec4 stadium = stadium_reflection(v_world, reflected);
    vec3 reflected_color = mix(sky, stadium.rgb, stadium.a);

    vec3 water = mix(scatter, floor_color, floor_visibility * 0.85);
    water *= 0.92 + 0.18 * clamp(steepness * 2.2, 0.0, 1.0);
    vec3 color = mix(water, reflected_color, fresnel);

    // Sun and moon paths: soft glints broken up by the wave facets.
    color += u_sun_color * sun_power
           * glitter(normal, view, u_sun_dir, 650.0) * 2.0;
    color += u_moon_color * moon_power
           * glitter(normal, view, u_moon_dir, 1500.0) * 1.3;
    color += floodlight_reflection(normal, view, u_lamp_power);

    // Foam: a broken band against the sea wall and around the island deck.
    float shore_gap = max(u_shore_x - v_world.x, 0.0);
    float shore_band = 1.0 - smoothstep(0.4, 9.0, shore_gap);
    float shore_noise = 0.5 + 0.25 * sin(v_world.z * 0.37 + u_time * 1.1
                              + sin(v_world.x * 0.21 - u_time * 0.7))
                            + 0.25 * sin(v_world.z * 1.40 - v_world.x * 0.6
                              + u_time * 0.7);
    float shore_foam = shore_band
                     * smoothstep(0.55, 0.95, shore_noise + shore_band * 0.28);

    float island_gap = max(0.0, superellipse_factor(v_world.xz) - 1.0)
                     * ISLAND_RADIUS;
    float island_band = 1.0 - smoothstep(0.0, 3.5, island_gap);
    float island_noise = 0.5 + 0.25 * sin(v_world.z * 0.61 - u_time * 1.3
                               + sin(v_world.x * 0.43 + u_time * 0.9))
                             + 0.25 * sin(v_world.z * 1.90 + v_world.x * 1.30
                               - u_time * 0.8);
    float island_foam = island_band
                      * smoothstep(0.52, 0.92,
                                   island_noise + island_band * 0.30);

    float foam = clamp(shore_foam + island_foam, 0.0, 1.0);
    vec3 foam_color = vec3(0.80, 0.86, 0.88)
                    * clamp(0.18 + 0.72 * day + 0.55 * u_lamp_power, 0.0, 1.2);
    color = mix(color, foam_color, foam * 0.66);

    float alpha = 1.0;
    if (u_underwater > 0.5) {
        // From below, the surface is a dark water boundary, not a sand beach
        // or a reflected stadium. Keep a faint surface glint, nothing more.
        vec3 boundary = u_water_deep + u_water_shallow * 0.22;
        float surface_fresnel = pow(1.0 - facing, 4.0);
        boundary = mix(boundary, sky * 0.14, clamp(surface_fresnel * 0.22,
                                                  0.0, 0.22));
        vec3 fogged = apply_fog(boundary, v_world);
        frag_color = vec4(to_display(fogged), 0.66);
        return;
    }

    vec3 fogged = apply_fog(color, v_world);
    frag_color = vec4(to_display(fogged), alpha);
}
