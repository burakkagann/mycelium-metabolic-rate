#version 330

// Renders spark particles as additive point sprites.
// Each particle has a position (pixel coords) and a life ratio (1 = new, 0 = dead).
// Particles glow brightly when young and fade out as they die.

#if defined VERTEX_SHADER

uniform vec2 resolution;
uniform float baseSize;

in vec2 in_pos;
in float in_life;

out float v_life;

void main() {
    // Convert pixel coords to clip space [-1, 1]
    vec2 ndc = (in_pos / resolution) * 2.0 - 1.0;
    gl_Position = vec4(ndc, 0.0, 1.0);

    v_life = in_life;

    // Point size: starts large, shrinks as life fades
    gl_PointSize = baseSize * (0.3 + 0.7 * in_life);
}

#elif defined FRAGMENT_SHADER

uniform vec3 sparkColor;

in float v_life;
out vec4 fragColor;

void main() {
    // Circular falloff from center of point sprite
    vec2 center = gl_PointCoord - 0.5;
    float dist = length(center) * 2.0;

    // Soft circle: smooth edge
    float alpha = 1.0 - smoothstep(0.3, 1.0, dist);

    // Fade with life
    alpha *= v_life * v_life;

    // Bright core, dimmer edges
    float brightness = 1.0 + (1.0 - dist) * 0.5;

    fragColor = vec4(sparkColor * brightness * alpha, alpha);
}

#endif
