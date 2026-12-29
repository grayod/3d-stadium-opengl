#version 330 core

in vec3 v_world;
in vec3 v_normal;
in vec2 v_uv;

out vec4 frag_color;

uniform sampler2D u_albedo_tex;
uniform vec3  u_tint;
uniform float u_opacity;        // how solid the glass is face-on
uniform float u_reflect;        // how much sky it mirrors
uniform float u_time;
uniform float u_lamp_power;

void main() {
    vec3 normal = normalize(v_normal);
    vec3 view = normalize(u_cam_pos - v_world);

    // The shell is one single-sided mesh, so make the normal face the camera
    // before using it; otherwise the far wall would mirror instead of clear.
    if (dot(normal, view) < 0.0) {
        normal = -normal;
    }

    // A very slow ripple, just enough that the reflection is not glassy-dead.
    float ripple = sin(v_world.y * 1.7 + u_time * 0.6 + v_world.x * 0.11) * 0.0035;
    normal = normalize(normal + vec3(ripple, 0.0, ripple * 0.7));

    // Glass is transparent face-on and mirrors the sky at grazing angles.
    float facing = clamp(dot(normal, view), 0.0, 1.0);
    float fresnel = pow(1.0 - facing, 4.0);

    vec3 reflected = reflect(-view, normal);
    reflected.y = max(reflected.y, 0.015);
    vec3 sky = sky_reflection(reflected);

    vec3 albedo = texture(u_albedo_tex, v_uv).rgb * u_tint;
    vec3 color = albedo * u_ambient * 0.8;
    color += sky * (u_reflect * (0.16 + 0.84 * fresnel));

    vec3 sun_half = normalize(u_sun_dir + view);
    float sun_power = u_sun_intensity * body_visibility(u_sun_dir);
    color += u_sun_color * sun_power
           * pow(max(dot(normal, sun_half), 0.0), 600.0) * 1.5;

    vec3 moon_half = normalize(u_moon_dir + view);
    float moon_power = u_moon_intensity * body_visibility(u_moon_dir);
    color += u_moon_color * moon_power
           * pow(max(dot(normal, moon_half), 0.0), 900.0) * 1.2;

    // A faint interior glow once the stadium lights are on.
    color += vec3(0.85, 0.92, 1.0) * u_lamp_power * 0.015;

    float alpha = clamp(u_opacity + (1.0 - u_opacity) * fresnel, 0.0, 1.0);
    frag_color = vec4(to_display(apply_fog(color, v_world)), alpha);
}
