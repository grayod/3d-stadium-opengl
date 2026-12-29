#version 330 core

layout(location = 0) in vec3 a_seed;    // random point inside the box, 0..1

uniform mat4  u_view_proj;
uniform vec3  u_center;                 // box centre; follows the camera
uniform vec3  u_box;
uniform float u_time;
uniform float u_fall_speed;             // metres per second
uniform float u_size;                   // flake diameter in metres
uniform float u_viewport_height;
uniform float u_tan_half_fov;
uniform float u_density;

out float v_alpha;

void main() {
    vec3 cell = a_seed;

    // Every flake falls at its own speed, so the field never looks like a grid.
    float speed = u_fall_speed * (0.65 + 0.70 * fract(a_seed.x * 7.31));
    cell.y -= u_time * speed / u_box.y;

    // A little sideways drift, like wind.
    cell.x += sin(u_time * 0.9 + a_seed.y * 41.0) * 0.010;
    cell.z += cos(u_time * 0.8 + a_seed.z * 29.0) * 0.010;

    vec3 inside = fract(cell);                          // wraps forever
    vec3 world = u_center + (inside - 0.5) * u_box;

    // Perspective-correct size: a flake has a fixed size in metres. Distance
    // is measured from the camera, not from the box centre.
    float distance_to_camera = length(world - u_cam_pos);
    float metres_per_pixel = 2.0 * distance_to_camera * u_tan_half_fov / u_viewport_height;
    gl_PointSize = clamp(u_size / max(metres_per_pixel, 0.00001), 1.0, 40.0);

    // Fade towards the box walls so the wrap is never visible.
    float edge = max(abs(inside.x - 0.5), abs(inside.z - 0.5)) * 2.0;
    v_alpha = u_density * (1.0 - smoothstep(0.80, 1.0, edge));

    gl_Position = u_view_proj * vec4(world, 1.0);
}
