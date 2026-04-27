#version 330

// Bloom post-processing: bright-pass + Gaussian blur + composite.
// Used for both the bright-pass extraction and the blur passes.

#if defined VERTEX_SHADER

in vec2 in_vert;
in vec2 in_uv;
out vec2 v_uv;

void main() {
    gl_Position = vec4(in_vert, 0.0, 1.0);
    v_uv = in_uv;
}

#elif defined FRAGMENT_SHADER

uniform sampler2D source;
uniform vec2 direction;        // (1/w, 0) for horizontal, (0, 1/h) for vertical
uniform float threshold;       // bright-pass threshold (0 = blur only)
uniform float intensity;       // bloom intensity multiplier

in vec2 v_uv;
out vec4 fragColor;

void main() {
    if (threshold > 0.001) {
        // Bright-pass mode: extract pixels above threshold
        vec3 color = texture(source, v_uv).rgb;
        float brightness = dot(color, vec3(0.2126, 0.7152, 0.0722));
        if (brightness < threshold) {
            fragColor = vec4(0.0, 0.0, 0.0, 1.0);
        } else {
            fragColor = vec4(color * intensity, 1.0);
        }
    } else {
        // Gaussian blur mode (9-tap, sigma ~= 2.5)
        float weights[5] = float[](0.227027, 0.1945946, 0.1216216,
                                    0.054054, 0.016216);
        vec3 result = texture(source, v_uv).rgb * weights[0];
        for (int i = 1; i < 5; i++) {
            vec2 offset = direction * float(i);
            result += texture(source, v_uv + offset).rgb * weights[i];
            result += texture(source, v_uv - offset).rgb * weights[i];
        }
        fragColor = vec4(result, 1.0);
    }
}

#endif
