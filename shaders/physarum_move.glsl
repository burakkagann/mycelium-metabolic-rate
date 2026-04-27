#version 430

layout(local_size_x = 128, local_size_y = 1, local_size_z = 1) in;

// Agent data: vec4(pos.x, pos.y, heading, activation)
layout(std430, binding = 0) buffer AgentBuffer {
    vec4 agents[];
};

// Atomic deposit counter (uint per pixel, column-major: x * height + y)
layout(std430, binding = 1) buffer CounterBuffer {
    uint counters[];
};

// Trail map (read-only for sensing)
layout(r16f, binding = 0) uniform readonly image2D trailMap;

uniform int width;
uniform int height;
uniform uint numAgents;
uniform float sensorAngle;      // radians
uniform float sensorDist;       // pixels
uniform float rotationAngle;    // radians
uniform float stepSize;         // pixels/frame
uniform float depositAmount;
uniform float windBias;         // heading bias from fan (radians/frame)
uniform float windAngle;        // current wind direction
uniform float time;             // for RNG seed variation
uniform float explorationRate;  // probability of ignoring trails (metric-driven)

// PCG hash for per-agent randomness
uint pcg_hash(uint v) {
    v = v * 747796405u + 2891336453u;
    uint word = ((v >> ((v >> 28u) + 4u)) ^ v) * 277803737u;
    return (word >> 22u) ^ word;
}

float randFloat(inout uint state) {
    state = pcg_hash(state);
    return float(state) * (1.0 / 4294967296.0);
}

// Sample trail map with toroidal wrapping
float sampleTrail(vec2 pos) {
    ivec2 p = ivec2(
        int(mod(pos.x + 0.5 + float(width), float(width))),
        int(mod(pos.y + 0.5 + float(height), float(height)))
    );
    return imageLoad(trailMap, p).x;
}

// Sense trail concentration at offset angle from heading
float sense(vec2 pos, float heading, float angleOffset) {
    float a = heading + angleOffset;
    vec2 sensePos = pos + sensorDist * vec2(cos(a), sin(a));
    return sampleTrail(sensePos);
}

void main() {
    uint idx = gl_GlobalInvocationID.x;
    if (idx >= numAgents) return;

    vec4 agent = agents[idx];
    vec2 pos = agent.xy;
    float heading = agent.z;
    float activation = agent.w;

    // Initialize RNG from agent index + time
    uint rng = pcg_hash(idx + uint(time * 1000.0));

    // Sense at three positions
    float sensedLeft   = sense(pos, heading, -sensorAngle);
    float sensedCenter = sense(pos, heading, 0.0);
    float sensedRight  = sense(pos, heading, sensorAngle);

    // Exploration: occasionally ignore trails entirely and walk randomly.
    // This seeds new structures and prevents permanent convergence.
    float newHeading = heading;
    bool exploring = (randFloat(rng) < explorationRate);

    if (exploring) {
        // Random walk: ignore all sensing, pick a new direction
        newHeading += (randFloat(rng) - 0.5) * 1.5;
    } else {
        // Saturation avoidance: if center trail is very strong,
        // the agent is on an overcrowded highway -- kick it off
        // with extra randomness proportional to concentration.
        float saturation = smoothstep(0.5, 0.95, sensedCenter);
        if (saturation > 0.0) {
            newHeading += (randFloat(rng) - 0.5) * saturation * 2.0;
        } else {
            // Classic Jones rotation logic
            if (sensedCenter > sensedLeft && sensedCenter > sensedRight) {
                // Keep going straight (center is strongest)
            } else if (sensedCenter < sensedLeft && sensedCenter < sensedRight) {
                // Both sides stronger than center: random turn
                if (randFloat(rng) < 0.5) {
                    newHeading -= rotationAngle;
                } else {
                    newHeading += rotationAngle;
                }
            } else if (sensedLeft > sensedRight) {
                newHeading -= rotationAngle;
            } else if (sensedRight > sensedLeft) {
                newHeading += rotationAngle;
            }
        }
    }

    // Apply wind bias (gentle directional push from fan simulation)
    float angleDiff = windAngle - newHeading;
    angleDiff = mod(angleDiff + 3.14159, 6.28318) - 3.14159;
    newHeading += angleDiff * windBias;

    // Gentle random perturbation for symmetry breaking
    newHeading += (randFloat(rng) - 0.5) * 0.12;

    // Move forward
    vec2 newPos = pos + stepSize * vec2(cos(newHeading), sin(newHeading));

    // Toroidal wrapping
    newPos.x = mod(newPos.x + float(width), float(width));
    newPos.y = mod(newPos.y + float(height), float(height));

    // Deposit: atomically increment counter at new position
    int px = int(newPos.x);
    int py = int(newPos.y);
    px = clamp(px, 0, width - 1);
    py = clamp(py, 0, height - 1);
    atomicAdd(counters[px * height + py], 1u);

    // Update activation based on local trail density
    float localTrail = sampleTrail(newPos);
    activation = activation * 0.98 + localTrail * 0.02;
    activation = clamp(activation, 0.0, 1.0);

    // Store updated agent
    agents[idx] = vec4(newPos, newHeading, activation);
}
