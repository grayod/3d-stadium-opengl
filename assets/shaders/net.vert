#version 330 core

// The goal net, bulged where the ball presses into it. Everything else uses
// lit.vert; this one exists so only net vertices move near the ball.

layout(location = 0) in vec3 a_position;
layout(location = 1) in vec3 a_normal;
layout(location = 2) in vec2 a_uv;

uniform mat4 u_model;
uniform mat4 u_view_proj;
uniform mat3 u_normal_mat;

uniform vec3  u_ball_pos;
uniform float u_ball_radius;
uniform float u_ball_bulge;

out vec3 v_world;
out vec3 v_normal;
out vec2 v_uv;

void main() {
    vec3 offset = a_position - u_ball_pos;
    float distance = length(offset);
    float influence = 1.0 - smoothstep(0.0, u_ball_radius, distance);
    influence *= influence;                    // soft pocket, not a cone

    vec3 direction = offset / max(distance, 1e-5);
    vec3 displaced = a_position + direction * (influence * u_ball_bulge);

    vec4 world = u_model * vec4(displaced, 1.0);
    v_world = world.xyz;
    v_normal = normalize(u_normal_mat * a_normal);
    v_uv = a_uv;
    gl_Position = u_view_proj * world;
}
