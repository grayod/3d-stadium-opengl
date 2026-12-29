#version 330 core

in float v_alpha;

out vec4 frag_color;

uniform vec3 u_flake_color;

void main() {
    // Round, soft-edged flake instead of a square sprite corner.
    vec2 offset = gl_PointCoord * 2.0 - 1.0;
    float radius = length(offset);
    if (radius > 1.0) {
        discard;
    }

    float softness = 1.0 - smoothstep(0.30, 1.0, radius);
    frag_color = vec4(to_display(u_flake_color), softness * v_alpha);
}
