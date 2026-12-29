#version 330 core

in vec3 v_world;
in vec3 v_normal;
in vec2 v_uv;

out vec4 frag_color;

uniform sampler2D u_albedo_tex;
uniform sampler2D u_normal_tex;
uniform sampler2D u_rough_tex;
uniform sampler2D u_ao_tex;

uniform sampler2D u_shadow_map;
uniform mat4  u_light_view_proj;
uniform float u_shadow_enabled;
uniform float u_shadow_bias;
uniform float u_shadow_texel_u;
uniform float u_shadow_texel_v;

uniform vec3  u_tint;
uniform float u_specular;
uniform float u_stripes;        // 1.0 on grass, 0.0 everywhere else
uniform float u_stripe_scale;   // metres between mown bands
uniform float u_snow;           // 0..1 settled snow cover
uniform float u_rain;           // 0..1 wet ground
uniform float u_underwater;     // 1 when the camera is below sea level
uniform float u_emissive;       // 1.0 on lamp lenses, 0.0 on everything else
uniform float u_lamp_power;     // 0 by day, 1 after dusk

// Build a tangent frame from screen-space derivatives, so meshes never need
// to carry tangents in their vertex data.
mat3 cotangent_frame(vec3 normal, vec3 position, vec2 uv) {
    vec3 dp1 = dFdx(position);
    vec3 dp2 = dFdy(position);
    vec2 duv1 = dFdx(uv);
    vec2 duv2 = dFdy(uv);

    vec3 dp2perp = cross(dp2, normal);
    vec3 dp1perp = cross(normal, dp1);

    vec3 tangent = dp2perp * duv1.x + dp1perp * duv2.x;
    vec3 bitangent = dp2perp * duv1.y + dp1perp * duv2.y;

    float scale = inversesqrt(max(dot(tangent, tangent), dot(bitangent, bitangent)));
    return mat3(tangent * scale, bitangent * scale, normal);
}

// Diffuse and Blinn-Phong highlight for one directional body.
vec2 light_terms(vec3 direction, vec3 normal, vec3 view, float shininess) {
    float diffuse = max(dot(normal, direction), 0.0);
    vec3 halfway = normalize(direction + view);
    float highlight = pow(max(dot(normal, halfway), 0.0), shininess);
    return vec2(diffuse, highlight);
}

// The four real towers, aimed at the pitch. This replaces the old single
// overhead fake: the stands now catch light from their own corner, and the
// pitch gets four crossing beams instead of a flat wash.
vec3 floodlight_terms(vec3 position, vec3 normal, float power) {
    if (power <= 0.001) {
        return vec3(0.0);
    }

    vec3 towers[4] = vec3[4](vec3(-40.0, 36.5, -112.0),
                             vec3( 40.0, 36.5, -112.0),
                             vec3(-40.0, 36.5,  112.0),
                             vec3( 40.0, 36.5,  112.0));
    vec3 total = vec3(0.0);
    for (int i = 0; i < 4; ++i) {
        vec3 to_light = towers[i] - position;
        float distance = length(to_light);
        vec3 direction = to_light / max(distance, 0.001);

        // Aim each bank at the centre spot; a wide cone covers the bowl.
        vec3 aim = -normalize(towers[i]);
        float cone = smoothstep(0.42, 0.74, dot(-direction, aim));
        float falloff = 1.0 / (1.0 + distance * distance * 0.00014);
        float lambert = max(dot(normal, direction), 0.0);

        total += vec3(0.82, 0.90, 1.00) * (lambert * cone * falloff);
    }
    return total * power * 2.2;
}

// Sun shadows: sample the directional depth map with 3x3 PCF.
float sun_shadow() {
    if (u_shadow_enabled < 0.5) {
        return 0.0;
    }
    vec4 light_space = u_light_view_proj * vec4(v_world, 1.0);
    vec3 proj = light_space.xyz / light_space.w;
    vec2 uv = proj.xy * 0.5 + 0.5;
    float current_depth = proj.z * 0.5 + 0.5;

    if (proj.z < -1.0 || proj.z > 1.0
        || uv.x < 0.0 || uv.x > 1.0 || uv.y < 0.0 || uv.y > 1.0) {
        return 0.0;
    }

    float shadow = 0.0;
    for (int x = -1; x <= 1; ++x) {
        for (int y = -1; y <= 1; ++y) {
            vec2 offset = vec2(float(x) * u_shadow_texel_u,
                               float(y) * u_shadow_texel_v);
            float closest = texture(u_shadow_map, uv + offset).r;
            shadow += (current_depth - u_shadow_bias > closest) ? 1.0 : 0.0;
        }
    }
    return shadow / 9.0;
}

void main() {
    vec4 albedo_sample = texture(u_albedo_tex, v_uv);
    vec3 albedo = albedo_sample.rgb * u_tint;

    // Mowing bands: a shader pattern so the grass texture stays seamless.
    if (u_stripes > 0.5) {
        float band = step(0.5, fract(v_world.z / u_stripe_scale));
        albedo *= mix(0.90, 1.10, band);
    }

    vec3 geometric_normal = normalize(v_normal);

    // Snow settles on what faces the sky; vertical faces stay bare. The cover
    // stops short of full so the surface underneath still reads as texture
    // rather than one flat white sheet.
    float sky_facing = smoothstep(0.15, 0.70, geometric_normal.y);
    float snow_cover = u_snow * sky_facing;

    if (snow_cover > 0.001) {
        // Underlying brightness (grass, paving joints, mown bands) stays as a
        // faint tint, which is what keeps the ground readable under snow.
        float base_luma = dot(albedo, vec3(0.2126, 0.7152, 0.0722));
        vec3 snow = vec3(0.84, 0.88, 0.93) * (0.78 + 0.34 * base_luma);
        albedo = mix(albedo, snow, snow_cover * 0.94);
    }

    vec3 map_normal = texture(u_normal_tex, v_uv).xyz * 2.0 - 1.0;
    map_normal = mix(map_normal, vec3(0.0, 0.0, 1.0), snow_cover * 0.55);  // soft drifts
    vec3 normal = normalize(cotangent_frame(geometric_normal, v_world, v_uv) * map_normal);

    // Wet surfaces go darker and glossier. Snow always wins, so a wet pitch
    // never turns into a mirror while it is still covered.
    float wet = u_rain * (1.0 - snow_cover);
    albedo *= mix(1.0, 0.66, wet);

    // Puddles gather in low patches on sky-facing ground when it is wet.
    float puddle_noise = hash31(vec3(floor(v_world.xz * 0.20), 0.0));
    float puddle = wet * sky_facing * smoothstep(0.55, 0.80, puddle_noise);
    albedo *= mix(1.0, 0.55, puddle);

    float roughness = clamp(texture(u_rough_tex, v_uv).g, 0.04, 1.0);
    roughness = mix(roughness, roughness * 0.55, wet);
    roughness = mix(roughness, 0.02, puddle);
    float shininess = 2.0 + 4096.0 * pow(1.0 - roughness, 4.0);
    float specular_amount = (0.04 + 0.6 * pow(1.0 - roughness, 3.0))
                          * (1.0 - 0.70 * snow_cover)
                          * (1.0 + 0.9 * wet)
                          * (1.0 + 2.0 * puddle);

    vec3 view = normalize(u_cam_pos - v_world);

    // Sun and moon are two independent lights. Each fades out as it sets, so
    // the transition from afternoon to night never flips the shadow direction.
    float sun_power = u_sun_intensity * body_visibility(u_sun_dir);
    float moon_power = u_moon_intensity * body_visibility(u_moon_dir);

    vec2 sun_terms = light_terms(u_sun_dir, normal, view, shininess);
    vec2 moon_terms = light_terms(u_moon_dir, normal, view, shininess);

    float shadow = sun_shadow();
    vec3 sun_diffuse = u_sun_color * (sun_power * sun_terms.x);
    vec3 moon_diffuse = u_moon_color * (moon_power * moon_terms.x);
    vec3 diffuse_light = sun_diffuse * (1.0 - shadow) + moon_diffuse;

    // Real floodlight towers, each a broad spot aimed at the centre spot.
    diffuse_light += floodlight_terms(v_world, normal, u_lamp_power);

    vec3 specular_light = u_sun_color * (sun_power * sun_terms.y) * (1.0 - shadow)
                        + u_moon_color * (moon_power * moon_terms.y);

    float ao = texture(u_ao_tex, v_uv).r;

    // Sky light comes from above: tops are brighter than undersides even
    // when both face away from the sun.
    vec3 ambient = u_ambient * (0.55 + 0.45 * clamp(normal.y * 0.5 + 0.5,
                                                    0.0, 1.0));

    vec3 color = albedo * (ambient * ao + diffuse_light);
    color += specular_light * specular_amount * u_specular;

    // Cheap environment reflection for every material: the sky in the mirror
    // direction, weighted by both roughness and the Fresnel angle. Puddles and
    // the metal roof pick this up strongly, rough grass almost not at all.
    vec3 mirror = reflect(-view, normal);
    mirror.y = max(mirror.y, 0.01);
    float fresnel = 0.04 + 0.96 * pow(1.0 - max(dot(normal, view), 0.0), 5.0);
    color += sky_reflection(mirror) * specular_amount * u_specular
           * fresnel * 0.32;

    // Lamp lenses emit their own light, which is why they only read as lamps
    // after dark.
    color += albedo * (u_emissive * u_lamp_power * 3.0);

    frag_color = vec4(to_display(apply_fog(color, v_world)), albedo_sample.a);
}
