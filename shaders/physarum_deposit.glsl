#version 430

layout(local_size_x = 32, local_size_y = 32, local_size_z = 1) in;

layout(std430, binding = 1) buffer CounterBuffer {
    uint counters[];
};

layout(r16f, binding = 0) uniform readonly image2D trailRead;
layout(r16f, binding = 1) uniform writeonly image2D trailWrite;

uniform int width;
uniform int height;
uniform float depositFactor;

void main() {
    ivec2 pos = ivec2(gl_GlobalInvocationID.xy);
    if (pos.x >= width || pos.y >= height) return;

    float prevValue = imageLoad(trailRead, pos).x;

    // Read and clear the counter for this pixel
    uint count = counters[pos.x * height + pos.y];

    // Soft deposit: sqrt to prevent hotspots from exploding
    float deposit = sqrt(float(min(count, 100u))) * depositFactor;

    // Hard trail cap: prevents any pixel from becoming infinitely dominant
    float newValue = min(prevValue + deposit, 1.0);
    imageStore(trailWrite, pos, vec4(newValue, 0.0, 0.0, 0.0));
}
