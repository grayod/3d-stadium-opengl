#version 330 core

layout(location = 0) in vec3 a_position;
layout(location = 3) in vec4 a_instance_matrix_0;
layout(location = 4) in vec4 a_instance_matrix_1;
layout(location = 5) in vec4 a_instance_matrix_2;
layout(location = 6) in vec4 a_instance_matrix_3;

uniform mat4 u_model;
uniform mat4 u_light_view_proj;

void main() {
    mat4 instance = mat4(a_instance_matrix_0, a_instance_matrix_1,
                         a_instance_matrix_2, a_instance_matrix_3);
    gl_Position = u_light_view_proj * u_model * instance
                * vec4(a_position, 1.0);
}
