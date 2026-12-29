#version 330 core

layout(location = 0) in vec3 a_position;
layout(location = 1) in vec3 a_normal;
layout(location = 2) in vec2 a_uv;
layout(location = 3) in vec4 a_joints;
layout(location = 4) in vec4 a_weights;

#define MAX_JOINTS 128

uniform mat4 u_model;
uniform mat4 u_view_proj;
uniform mat3 u_normal_mat;
uniform mat4 u_joints[MAX_JOINTS];

out vec3 v_world;
out vec3 v_normal;
out vec2 v_uv;

void main() {
    mat4 skin = a_weights.x * u_joints[int(a_joints.x)]
              + a_weights.y * u_joints[int(a_joints.y)]
              + a_weights.z * u_joints[int(a_joints.z)]
              + a_weights.w * u_joints[int(a_joints.w)];

    vec4 skinned = skin * vec4(a_position, 1.0);
    vec4 world = u_model * skinned;

    v_world = world.xyz;
    v_normal = normalize(u_normal_mat * mat3(skin) * a_normal);
    v_uv = a_uv;
    gl_Position = u_view_proj * world;
}
