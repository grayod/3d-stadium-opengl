#version 330 core

layout(location = 0) in vec3 a_seed;    // random point inside the box, 0..1

uniform mat4  u_view_proj;
uniform vec3  u_center;                 // box centre; follows the camera
uniform vec3  u_box;
uniform float u_time;
uniform float u_fall_speed;             // metres per second
uniform float u_size;                   // streak length in metres
uniform float u_viewport_height;
uniform float u_tan_half_fov;
uniform float u_density;
uniform float u_wind;                   // sideways metres per metre fallen

out float v_alpha;
out float v_width;
out vec3  v_world;

void main() {
    vec3 cell = a_seed;

    // Drops fall faster than flakes and vary less, so the field reads as rain.
    float speed = u_fall_speed * (0.80 + 0.40 * fract(a_seed.x * 13.7));
    float fallen = u_time * speed;

    cell.y -= fallen / u_box.y;
    cell.x += fallen * u_wind / u_box.x;

    vec3 inside = fract(cell);                          // wraps forever
    vec3 world = u_center + (inside - 0.5) * u_box;
    v_world = world;

    // The sprite is square, but the fragment shader keeps only a thin streak,
    // so the point size is the streak length.
    float distance_to_camera = length(world - u_cam_pos);
    float metres_per_pixel = 2.0 * distance_to_camera * u_tan_half_fov / u_viewport_height;
    gl_PointSize = clamp(u_size / max(metres_per_pixel, 0.00001), 1.0, 64.0);

    // Keep the streak at least about one pixel wide, otherwise a distant drop
    // falls between fragment centres and disappears.
    v_width = clamp(1.4 / gl_PointSize, 0.05, 0.50);

    // Fade towards the box walls so the wrap is never visible.
    float edge = max(abs(inside.x - 0.5), abs(inside.z - 0.5)) * 2.0;
    v_alpha = u_density * (1.0 - smoothstep(0.80, 1.0, edge));

    gl_Position = u_view_proj * vec4(world, 1.0);
}
