#version 330 core

in vec2 v_ndc;

out vec4 frag_color;

uniform vec3  u_cam_forward;
uniform vec3  u_cam_right;
uniform vec3  u_cam_up;
uniform float u_tan_half_fov;
uniform float u_aspect;
uniform float u_underwater;

void main() {
    vec3 direction = normalize(
        u_cam_forward
        + u_cam_right * (v_ndc.x * u_tan_half_fov * u_aspect)
        + u_cam_up * (v_ndc.y * u_tan_half_fov)
    );
    vec3 color = sky_color(direction);
    if (u_underwater > 0.5) {
        color = mix(vec3(0.01, 0.05, 0.09), color * 0.12, 0.25);
    }
    frag_color = vec4(to_display(color), 1.0);
}
