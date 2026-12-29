#version 330 core

// FXAA 3.11 (console variant) applied while stretching the render target to
// the window. Cheap compared with 4x MSAA and it smooths the stair steps that
// MSAA-off left on stand rails, seats and roof edges.

in vec2 v_ndc;
out vec4 frag_color;

uniform sampler2D u_source;
uniform vec2 u_texel;        // one texel of the low-resolution target

float luma(vec3 color) {
    return dot(color, vec3(0.299, 0.587, 0.114));
}

void main() {
    vec2 uv = v_ndc * 0.5 + 0.5;

    vec3 rgbM  = texture(u_source, uv).rgb;
    vec3 rgbNW = texture(u_source, uv + vec2(-1.0, -1.0) * u_texel).rgb;
    vec3 rgbNE = texture(u_source, uv + vec2( 1.0, -1.0) * u_texel).rgb;
    vec3 rgbSW = texture(u_source, uv + vec2(-1.0,  1.0) * u_texel).rgb;
    vec3 rgbSE = texture(u_source, uv + vec2( 1.0,  1.0) * u_texel).rgb;

    float lumaM  = luma(rgbM);
    float lumaNW = luma(rgbNW);
    float lumaNE = luma(rgbNE);
    float lumaSW = luma(rgbSW);
    float lumaSE = luma(rgbSE);

    float lumaMin = min(lumaM, min(min(lumaNW, lumaNE), min(lumaSW, lumaSE)));
    float lumaMax = max(lumaM, max(max(lumaNW, lumaNE), max(lumaSW, lumaSE)));

    // No high-contrast edge here: keep the pixel.
    if (lumaMax - lumaMin < max(0.0312, lumaMax * 0.125)) {
        frag_color = vec4(rgbM, 1.0);
        return;
    }

    // Edge direction from the luma gradient.
    vec2 direction;
    direction.x = -((lumaNW + lumaNE) - (lumaSW + lumaSE));
    direction.y =  ((lumaNW + lumaSW) - (lumaNE + lumaSE));

    float reduce = max((lumaNW + lumaNE + lumaSW + lumaSE) * 0.03125, 0.0078125);
    float scale = 1.0 / (min(abs(direction.x), abs(direction.y)) + reduce);
    direction = clamp(direction * scale, vec2(-8.0), vec2(8.0)) * u_texel;

    vec3 rgbA = 0.5 * (texture(u_source, uv + direction * (1.0 / 3.0 - 0.5)).rgb
                    + texture(u_source, uv + direction * (2.0 / 3.0 - 0.5)).rgb);
    vec3 rgbB = rgbA * 0.5
              + 0.25 * (texture(u_source, uv - direction * 0.5).rgb
                      + texture(u_source, uv + direction * 0.5).rgb);

    float lumaB = luma(rgbB);
    frag_color = vec4((lumaB < lumaMin || lumaB > lumaMax) ? rgbA : rgbB, 1.0);
}
