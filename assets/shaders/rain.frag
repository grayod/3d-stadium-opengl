#version 330 core

in float v_alpha;
in float v_width;
in vec3  v_world;

out vec4 frag_color;

uniform vec3  u_drop_color;
uniform float u_slant;          // sideways lean per streak length

void main() {
    // Turn the square sprite into a thin slanted streak.
    vec2 point = gl_PointCoord;
    point.x -= (point.y - 0.5) * u_slant;

    float across = abs(point.x - 0.5);
    if (across > v_width) {
        discard;
    }

    float body = 1.0 - smoothstep(0.0, v_width, across);
    float ends = smoothstep(0.0, 0.12, point.y)
               * (1.0 - smoothstep(0.88, 1.0, point.y));

    vec3 color = apply_fog(u_drop_color, v_world);
    frag_color = vec4(to_display(color), body * ends * v_alpha * 0.45);
}
