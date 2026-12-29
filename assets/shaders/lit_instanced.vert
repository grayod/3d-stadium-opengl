#version 330 core

layout(location = 0) in vec3 a_position;
layout(location = 1) in vec3 a_normal;
layout(location = 2) in vec2 a_uv;
layout(location = 3) in vec4 a_instance_matrix_0;
layout(location = 4) in vec4 a_instance_matrix_1;
layout(location = 5) in vec4 a_instance_matrix_2;
layout(location = 6) in vec4 a_instance_matrix_3;

uniform mat4 u_model;
uniform mat4 u_view_proj;

out vec3 v_world;
out vec3 v_normal;
out vec2 v_uv;

void main() {
    mat4 instance = mat4(a_instance_matrix_0, a_instance_matrix_1,
                         a_instance_matrix_2, a_instance_matrix_3);
    mat4 model = u_model * instance;
    vec4 world = model * vec4(a_position, 1.0);
    v_world = world.xyz;
    v_normal = normalize(mat3(model) * a_normal);
    v_uv = a_uv;
    gl_Position = u_view_proj * world;
}
