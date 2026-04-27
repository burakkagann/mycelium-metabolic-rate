#version 330

// Instanced line rendering for neural connections.
// Each instance is one connection line rendered as an oriented quad.

#if defined VERTEX_SHADER

// Per-vertex: unit quad geometry
in vec2 in_vert;           // x=[0,1] along line, y=[-0.5,0.5] perpendicular

// Per-instance: connection data
in vec2 in_pointA;         // start point (pixels)
in vec2 in_pointB;         // end point (pixels)
in float in_weight;        // connection strength [0,1]
in float in_pulse;         // signal pulse progress [0,1], -1 = no pulse

uniform vec2 resolution;
uniform float lineWidth;

out float v_weight;
out float v_along;         // position along line [0,1]
out float v_pulse;

void main() {
    // Compute line basis vectors
    vec2 lineDir = in_pointB - in_pointA;
    float lineLen = length(lineDir);

    // Perpendicular direction
    vec2 perpDir;
    if (lineLen > 0.001) {
        perpDir = normalize(vec2(-lineDir.y, lineDir.x));
    } else {
        perpDir = vec2(0.0, 1.0);
    }

    // Width scales with connection weight
    float w = lineWidth * (0.3 + 0.7 * in_weight);

    // Position in pixel space
    vec2 point = in_pointA + lineDir * in_vert.x + perpDir * w * in_vert.y;

    // Convert to clip space [-1, 1]
    gl_Position = vec4(
        2.0 * point.x / resolution.x - 1.0,
        1.0 - 2.0 * point.y / resolution.y,  // flip Y for screen coords
        0.0, 1.0
    );

    v_weight = in_weight;
    v_along = in_vert.x;
    v_pulse = in_pulse;
}

#elif defined FRAGMENT_SHADER

uniform vec3 connectionColor;
uniform vec3 pulseColor;

in float v_weight;
in float v_along;
in float v_pulse;
out vec4 fragColor;

void main() {
    // Base connection opacity from weight (equal presence with trail)
    float alpha = v_weight * 0.85;

    // Soft edges (fade at perpendicular extremes - handled by quad width)
    // Fade at line endpoints for organic look
    float endFade = smoothstep(0.0, 0.08, v_along) *
                    smoothstep(1.0, 0.92, v_along);
    alpha *= endFade;

    vec3 color = connectionColor;

    // Signal pulse: bright dot traveling along the connection
    if (v_pulse >= 0.0 && v_pulse <= 1.0) {
        float pulseDist = abs(v_along - v_pulse);
        float pulseGlow = exp(-pulseDist * pulseDist * 200.0);
        color = mix(color, pulseColor, pulseGlow);
        alpha += pulseGlow * 0.8;
    }

    alpha = clamp(alpha, 0.0, 1.0);
    fragColor = vec4(color * alpha, alpha);
}

#endif
