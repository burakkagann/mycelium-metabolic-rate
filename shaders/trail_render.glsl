#version 330

// Renders the trail map to screen with temperature-driven agent coloring.
// Background stays dark. Trail intensity maps to brightness.
// Temperature controls the hue: cold blue -> hot red.

#if defined VERTEX_SHADER

in vec2 in_vert;
in vec2 in_uv;
out vec2 v_uv;

void main() {
    gl_Position = vec4(in_vert, 0.0, 1.0);
    v_uv = in_uv;
}

#elif defined FRAGMENT_SHADER

uniform sampler2D trailMap;
uniform float gamma;

// Temperature-driven tint color (interpolated on CPU, smoothed)
// Goes from cold blue (0.15, 0.4, 1.0) to hot red (1.0, 0.2, 0.05)
uniform vec3 agentColor;

// Secondary highlight color for brightest areas
uniform vec3 highlightColor;

// Background noise
uniform bool bgNoiseEnabled;
uniform float bgNoiseIntensity;
uniform float bgNoiseScale;
uniform float bgNoiseTime;

in vec2 v_uv;
out vec4 fragColor;

// Smooth value noise via hash + interpolation
float hash2D(vec2 p) {
    vec3 p3 = fract(vec3(p.xyx) * 0.1031);
    p3 += dot(p3, p3.yzx + 33.33);
    return fract((p3.x + p3.y) * p3.z);
}

float valueNoise(vec2 p) {
    vec2 i = floor(p);
    vec2 f = fract(p);
    f = f * f * (3.0 - 2.0 * f);  // smoothstep
    float a = hash2D(i);
    float b = hash2D(i + vec2(1.0, 0.0));
    float c = hash2D(i + vec2(0.0, 1.0));
    float d = hash2D(i + vec2(1.0, 1.0));
    return mix(mix(a, b, f.x), mix(c, d, f.x), f.y);
}

void main() {
    float val = texture(trailMap, v_uv).r;

    // Gamma correction for contrast
    val = pow(clamp(val, 0.0, 1.0), gamma);

    // Intensity-based coloring:
    // - Near zero: black (background stays dark)
    // - Low intensity: dim version of agent color
    // - Mid intensity: full agent color
    // - High intensity: blend toward bright highlight
    // Overall brightness cap (keeps fine detail visible)
    val *= 0.7;

    vec3 color;
    if (val < 0.5) {
        // Dark to agent color
        float t = val * 2.0;
        color = agentColor * t;
    } else {
        // Agent color to highlight (only the very brightest cores)
        float t = (val - 0.5) * 2.0;
        color = mix(agentColor, highlightColor, t * t * t);
    }

    // Background noise: only visible where trail is near zero
    if (bgNoiseEnabled && bgNoiseIntensity > 0.0001) {
        float trailMask = 1.0 - smoothstep(0.0, 0.08, val);
        vec2 noiseCoord = v_uv * bgNoiseScale + vec2(bgNoiseTime * 0.3, bgNoiseTime * 0.2);
        float n = valueNoise(noiseCoord) * 0.6 + valueNoise(noiseCoord * 2.5) * 0.3 + valueNoise(noiseCoord * 6.0) * 0.1;
        color += agentColor * n * bgNoiseIntensity * trailMask;
    }

    fragColor = vec4(color, 1.0);
}

#endif
