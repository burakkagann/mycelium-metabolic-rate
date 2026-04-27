#version 430

layout(local_size_x = 32, local_size_y = 32, local_size_z = 1) in;

layout(r16f, binding = 0) uniform readonly image2D trailRead;
layout(r16f, binding = 1) uniform writeonly image2D trailWrite;

uniform int width;
uniform int height;
uniform float decayFactor;
// Per-channel decay offsets for warm->cool trail color aging
// (applied in the trail_render fragment shader, not here --
//  this shader operates on single-channel trail intensity)

ivec2 wrapPos(ivec2 pos) {
    return ivec2(
        (pos.x + width) % width,
        (pos.y + height) % height
    );
}

void main() {
    ivec2 pos = ivec2(gl_GlobalInvocationID.xy);
    if (pos.x >= width || pos.y >= height) return;

    // 3x3 mean filter (box blur for diffusion)
    float sum = 0.0;
    for (int dy = -1; dy <= 1; dy++) {
        for (int dx = -1; dx <= 1; dx++) {
            sum += imageLoad(trailRead, wrapPos(pos + ivec2(dx, dy))).x;
        }
    }
    float blurred = sum / 9.0;

    // Concentration-dependent decay: strong trails fade faster.
    // This prevents dominant trails from starving smaller structures.
    // At low intensity decay is gentle; at high intensity it accelerates.
    float concentrationPenalty = smoothstep(0.3, 0.9, blurred) * 0.08;
    float effectiveDecay = decayFactor - concentrationPenalty;
    float decayed = blurred * effectiveDecay;

    imageStore(trailWrite, pos, vec4(decayed, 0.0, 0.0, 0.0));
}
