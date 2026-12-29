#version 330 core

out vec2 v_ndc;

void main() {
    // One oversized triangle covering the screen, generated from the vertex id.
    vec2 position = vec2(
        (gl_VertexID == 1) ? 3.0 : -1.0,
        (gl_VertexID == 2) ? 3.0 : -1.0
    );
    v_ndc = position;
    gl_Position = vec4(position, 1.0, 1.0);
}
