#version 330

// Final compositing shader: combines trail layer + bloom + vignette.

#if defined VERTEX_SHADER

in vec2 in_vert;
in vec2 in_uv;
out vec2 v_uv;

void main() {
    gl_Position = vec4(in_vert, 0.0, 1.0);
    v_uv = in_uv;
}

#elif defined FRAGMENT_SHADER

uniform sampler2D trailLayer;
uniform sampler2D bloomLayer;
uniform sampler2D hudLayer;

uniform float vignetteStrength;
uniform float vignetteRadius;
uniform vec2 resolution;
uniform bool bloomEnabled;
uniform bool hudEnabled;

// Chromatic aberration
uniform bool chromaticEnabled;
uniform float chromaticStrength;

// Film grain
uniform bool grainEnabled;
uniform float grainIntensity;
uniform float time;

// CRT / Scanlines
uniform bool crtEnabled;
uniform float crtCurvature;
uniform float scanlineIntensity;

in vec2 v_uv;
out vec4 fragColor;

// CRT barrel distortion: bends UV coords outward from center
vec2 barrelDistort(vec2 uv, float k) {
    vec2 center = uv - 0.5;
    float r2 = dot(center, center);
    return uv + center * r2 * k;
}

// Fast hash for film grain (returns 0..1)
float hash(vec2 p) {
    vec3 p3 = fract(vec3(p.xyx) * 0.1031);
    p3 += dot(p3, p3.yzx + 33.33);
    return fract((p3.x + p3.y) * p3.z);
}

void main() {
    // CRT barrel distortion: warp UVs before any texture sampling
    vec2 uv = v_uv;
    if (crtEnabled && crtCurvature > 0.0001) {
        uv = barrelDistort(uv, crtCurvature);
        // Black outside the warped region
        if (uv.x < 0.0 || uv.x > 1.0 || uv.y < 0.0 || uv.y > 1.0) {
            fragColor = vec4(0.0, 0.0, 0.0, 1.0);
            return;
        }
    }

    vec3 color;

    // Chromatic aberration: offset RGB channels radially from center
    if (chromaticEnabled && chromaticStrength > 0.0001) {
        vec2 center = uv - 0.5;
        float dist = length(center);
        vec2 dir = center * chromaticStrength * dist;

        float r = texture(trailLayer, uv + dir).r;
        float g = texture(trailLayer, uv).g;
        float b = texture(trailLayer, uv - dir).b;
        color = vec3(r, g, b);
    } else {
        color = texture(trailLayer, uv).rgb;
    }

    // Add bloom (additive)
    if (bloomEnabled) {
        color += texture(bloomLayer, uv).rgb;
    }

    // Vignette: radial darkening at edges
    if (vignetteStrength > 0.001) {
        vec2 center = uv - 0.5;
        float dist = length(center * vec2(resolution.x / resolution.y, 1.0));
        float vignette = smoothstep(vignetteRadius, vignetteRadius + 0.5,
                                    dist);
        color *= 1.0 - vignette * vignetteStrength;
    }

    // Film grain: per-pixel noise that changes every frame
    if (grainEnabled && grainIntensity > 0.0001) {
        vec2 grainCoord = gl_FragCoord.xy + vec2(time * 100.0, time * 77.7);
        float noise = hash(grainCoord) * 2.0 - 1.0;  // -1..1
        color += vec3(noise * grainIntensity);
    }

    // Scanlines: darken every other row for CRT feel
    if (crtEnabled && scanlineIntensity > 0.0001) {
        float scanline = sin(gl_FragCoord.y * 3.14159) * 0.5 + 0.5;
        color *= 1.0 - scanlineIntensity * (1.0 - scanline);
    }

    // HUD overlay (alpha-blended)
    if (hudEnabled) {
        vec4 hud = texture(hudLayer, v_uv);
        color = mix(color, hud.rgb, hud.a);
    }

    // Clamp to prevent HDR overflow
    color = clamp(color, 0.0, 1.0);

    fragColor = vec4(color, 1.0);
}

#endif
