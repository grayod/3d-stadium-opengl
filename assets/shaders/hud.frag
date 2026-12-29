#version 330 core

in vec4 v_color;

out vec4 frag_color;

void main() {
    // UI colours are authored in display space, so no gamma here.
    frag_color = v_color;
}
