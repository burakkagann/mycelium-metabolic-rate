"""
Neural-Mycelium Network Engine
================================
GPU-accelerated Physarum + Hebbian connection network whose visual
parameters are driven by live hardware metrics. The GPU's own thermal
state, clocks, and load shape the art it produces -- a self-referential
feedback loop between machine and image.

Metric Map:
  GPU Temperature  -> Agent color (blue->red) + Decay factor
  GPU Utilization  -> Exploration rate + Deposit amount
  CPU Load         -> Agent count (0->200K)
  GPU Clock Speed  -> Step size + Sensor angle
  Power Draw       -> Connection radius + Max connections
  VRAM Usage       -> Sensor distance
  Fan Speed        -> Wind bias

Controls:
    ESC / Q     Quit
    SPACE       Pause / Resume
    F           Toggle fullscreen
    B           Toggle bloom
    C           Toggle chromatic aberration
    G           Toggle film grain
    T           Toggle CRT / scanlines
    K           Toggle spark particles
    N           Toggle background noise
    H           Toggle extended HUD (Shift+H hides HUD)
    S           Save screenshot
"""
import os
import math

import numpy as np
import pygame
from pygame.locals import DOUBLEBUF, OPENGL, FULLSCREEN
import moderngl
from scipy.spatial import cKDTree

import config
from gpu_monitor import GPUMonitor, remap
from hud import render_hud


# ---------------------------------------------------------------------------
# Shader loading utility
# ---------------------------------------------------------------------------

def load_shader(filename):
    """Read a GLSL shader file from the shaders directory."""
    path = os.path.join(config.SHADER_DIR, filename)
    with open(path, 'r') as f:
        return f.read()


def make_program(ctx, glsl_source):
    """Create a moderngl program from combined vertex+fragment GLSL source.

    The source uses #if defined VERTEX_SHADER / FRAGMENT_SHADER guards.
    Inserts the #define after the #version line.
    """
    lines = glsl_source.split('\n')
    # Find the #version line
    version_idx = 0
    for i, line in enumerate(lines):
        if line.strip().startswith('#version'):
            version_idx = i
            break

    version_line = lines[version_idx]
    rest = '\n'.join(lines[version_idx + 1:])
    vs = version_line + '\n#define VERTEX_SHADER\n' + rest
    fs = version_line + '\n#define FRAGMENT_SHADER\n' + rest
    return ctx.program(vertex_shader=vs, fragment_shader=fs)


# ---------------------------------------------------------------------------
# Fullscreen quad geometry
# ---------------------------------------------------------------------------

def create_fullscreen_quad(ctx, program):
    """Create a VAO for a fullscreen quad (two triangles)."""
    vertices = np.array([
        # x,    y,    u,   v
        -1.0, -1.0,  0.0, 0.0,
         1.0, -1.0,  1.0, 0.0,
        -1.0,  1.0,  0.0, 1.0,
         1.0,  1.0,  1.0, 1.0,
    ], dtype='f4')
    indices = np.array([0, 1, 2, 1, 2, 3], dtype='i4')

    vbo = ctx.buffer(vertices)
    ibo = ctx.buffer(indices)

    content = [(vbo, '2f 2f', 'in_vert', 'in_uv')]
    return ctx.vertex_array(program, content, ibo)


# ---------------------------------------------------------------------------
# Connection line quad geometry
# ---------------------------------------------------------------------------

def create_line_quad(ctx, program, connection_vbo):
    """Create a VAO for instanced line rendering."""
    # Unit quad: 6 vertices (2 triangles)
    quad = np.array([
        # x (along), y (perpendicular)
        0.0, -0.5,
        1.0, -0.5,
        1.0,  0.5,
        0.0, -0.5,
        1.0,  0.5,
        0.0,  0.5,
    ], dtype='f4')
    quad_vbo = ctx.buffer(quad)

    content = [
        (quad_vbo, '2f', 'in_vert'),
        # Per-instance: pointA(2f) + pointB(2f) + weight(1f) + pulse(1f)
        (connection_vbo, '2f 2f 1f 1f /i', 'in_pointA', 'in_pointB',
         'in_weight', 'in_pulse'),
    ]
    return ctx.vertex_array(program, content)


# ---------------------------------------------------------------------------
# Main engine class
# ---------------------------------------------------------------------------

class NeuralMyceliumEngine:
    """GPU-accelerated Physarum + Hebbian connection network engine.

    Live hardware metrics drive every visual parameter. See module
    docstring for the full metric -> visual mapping.
    """

    def __init__(self):
        # Initialize pygame with OpenGL context
        pygame.init()
        pygame.display.gl_set_attribute(
            pygame.GL_CONTEXT_MAJOR_VERSION, 4)
        pygame.display.gl_set_attribute(
            pygame.GL_CONTEXT_MINOR_VERSION, 3)
        pygame.display.gl_set_attribute(
            pygame.GL_CONTEXT_PROFILE_MASK,
            pygame.GL_CONTEXT_PROFILE_CORE)

        self.fullscreen = False
        self.display = pygame.display.set_mode(
            (config.WIDTH, config.HEIGHT), DOUBLEBUF | OPENGL)
        pygame.display.set_caption("Neural-Mycelium Network [V2]")

        # Create ModernGL context from pygame's GL context
        self.ctx = moderngl.create_context()
        self.ctx.enable(moderngl.BLEND)
        self.ctx.blend_func = (
            moderngl.SRC_ALPHA, moderngl.ONE_MINUS_SRC_ALPHA)

        print(f"  [ENGINE] GL: {self.ctx.info['GL_VERSION']}")
        print(f"  [ENGINE] GPU: {self.ctx.info['GL_RENDERER']}")

        # State
        self.frame = 0
        self.paused = False
        self.bloom_enabled = config.BLOOM_ENABLED
        self.chromatic_enabled = config.CHROMATIC_ABERRATION_ENABLED
        self.chromatic_strength = 0.0  # Driven by power_draw each frame
        self.grain_enabled = config.FILM_GRAIN_ENABLED
        self.crt_enabled = config.CRT_ENABLED
        self.bloom_intensity = config.BLOOM_INTENSITY_MIN
        self.bloom_threshold = config.BLOOM_THRESHOLD_MIN
        self.spark_enabled = config.SPARK_ENABLED
        self.bg_noise_enabled = config.BG_NOISE_ENABLED
        self.bg_noise_scale = config.BG_NOISE_SCALE_MIN
        self.hud_extended = False
        self.hud_visible = True
        self.running = True
        self.wind_angle = 0.0

        # Smoothed color temperature (very slow transitions)
        self.color_temp_smoothed = 0.0  # 0 = cold blue, 1 = hot red

        # Smoothed connection parameters (prevent jarring changes).
        # Seed at the midpoint of the power-driven MIN/MAX ranges so the
        # first frames look reasonable while the EMA converges.
        self.conn_radius_smoothed = (
            config.CONNECTION_RADIUS_MIN + config.CONNECTION_RADIUS_MAX) * 0.5
        self.conn_max_smoothed = float(
            config.MAX_CONNECTIONS_MIN + config.MAX_CONNECTIONS_MAX) * 0.5

        # Agent count (driven by CPU load each frame)
        self.num_agents = config.AGENTS_DEFAULT

        # GPU monitor
        self.monitor = GPUMonitor()

        # Connection network state (CPU-managed)
        self.connections = np.zeros((config.MAX_CONNECTIONS_MAX, 6),
                                   dtype='f4')
        self.num_connections = 0
        self.connection_weights = {}  # (i, j) -> weight
        self.pulses = []  # list of (conn_idx, progress, speed)

        # Activation tracking for sampled agents
        self.agent_activations = np.zeros(config.CONNECTION_SAMPLE_COUNT,
                                          dtype='f4')

        # Spark particles: x, y, vx, vy, life, maxLife per particle
        self.spark_particles = np.zeros((config.MAX_SPARK_PARTICLES, 6),
                                        dtype='f4')
        self.num_sparks = 0

        # Initialize GPU resources
        self._init_shaders()
        self._init_buffers()
        self._init_agents()
        self._init_render_targets()

        # Performance tracking
        self.clock = pygame.time.Clock()
        self.fps = 60.0
        self.frame_times = []

    def _init_shaders(self):
        """Compile all compute and rendering shaders."""
        # Compute shaders (Physarum pipeline)
        self.cs_move = self.ctx.compute_shader(
            load_shader('physarum_move.glsl'))
        self.cs_deposit = self.ctx.compute_shader(
            load_shader('physarum_deposit.glsl'))
        self.cs_diffuse = self.ctx.compute_shader(
            load_shader('physarum_diffuse.glsl'))

        # Rendering programs
        trail_src = load_shader('trail_render.glsl')
        self.prog_trail = make_program(self.ctx, trail_src)

        conn_src = load_shader('connection_render.glsl')
        self.prog_connections = make_program(self.ctx, conn_src)

        bloom_src = load_shader('bloom.glsl')
        self.prog_bloom = make_program(self.ctx, bloom_src)

        composite_src = load_shader('composite.glsl')
        self.prog_composite = make_program(self.ctx, composite_src)

        spark_src = load_shader('spark_render.glsl')
        self.prog_spark = make_program(self.ctx, spark_src)

        print("  [ENGINE] All shaders compiled successfully")

    def _init_buffers(self):
        """Create GPU buffers for agents, counters, and trails."""
        # Agent SSBO: vec4(pos.x, pos.y, heading, activation) per agent
        self.agent_buf = self.ctx.buffer(
            reserve=config.AGENTS_MAX * 16)

        # Deposit counter buffer: uint per pixel
        self.counter_buf = self.ctx.buffer(
            reserve=config.WIDTH * config.HEIGHT * 4)

        # Trail map textures (ping-pong): single-channel R16F
        self.trail_A = self.ctx.texture(
            (config.WIDTH, config.HEIGHT), 1, dtype='f2')
        self.trail_B = self.ctx.texture(
            (config.WIDTH, config.HEIGHT), 1, dtype='f2')
        self.trail_A.filter = (moderngl.LINEAR, moderngl.LINEAR)
        self.trail_B.filter = (moderngl.LINEAR, moderngl.LINEAR)
        self.trail_A.repeat_x = True
        self.trail_A.repeat_y = True
        self.trail_B.repeat_x = True
        self.trail_B.repeat_y = True

        # Connection line VBO (updated from CPU each frame)
        # Use MAX_CONNECTIONS_MAX for buffer size to handle power-driven scaling
        self.connection_vbo = self.ctx.buffer(
            reserve=config.MAX_CONNECTIONS_MAX * 24)

        # Fullscreen quad VAOs for each rendering program
        self.quad_trail = create_fullscreen_quad(
            self.ctx, self.prog_trail)
        self.quad_bloom = create_fullscreen_quad(
            self.ctx, self.prog_bloom)
        self.quad_composite = create_fullscreen_quad(
            self.ctx, self.prog_composite)

        # Connection line VAO (instanced)
        self.vao_connections = create_line_quad(
            self.ctx, self.prog_connections, self.connection_vbo)

        # Spark particle VBO: per particle = pos(2f) + life(1f) = 12 bytes
        self.spark_vbo = self.ctx.buffer(
            reserve=config.MAX_SPARK_PARTICLES * 12)
        self.vao_sparks = self.ctx.vertex_array(
            self.prog_spark,
            [(self.spark_vbo, '2f 1f', 'in_pos', 'in_life')])

        print("  [ENGINE] GPU buffers allocated")

    def _init_agents(self):
        """Initialize agent positions, headings, and activations."""
        rng = np.random.RandomState(config.SEED)
        agents = np.zeros((self.num_agents, 4), dtype='f4')

        # Spawn agents in clusters around center for organic initial pattern
        cx, cy = config.WIDTH / 2.0, config.HEIGHT / 2.0
        spread = min(config.WIDTH, config.HEIGHT) * 0.35

        agents[:, 0] = rng.normal(cx, spread, self.num_agents).clip(
            0, config.WIDTH - 1)
        agents[:, 1] = rng.normal(cy, spread, self.num_agents).clip(
            0, config.HEIGHT - 1)
        agents[:, 2] = rng.uniform(0, 2 * np.pi, self.num_agents)
        agents[:, 3] = rng.uniform(0.0, 0.3, self.num_agents)

        self.agent_buf.write(agents.tobytes())
        print(f"  [ENGINE] {self.num_agents:,} agents initialized")

    def _init_render_targets(self):
        """Create FBOs for trail rendering, bloom, and compositing."""
        # Trail render FBO (renders color-mapped trail)
        self.trail_color_tex = self.ctx.texture(
            (config.WIDTH, config.HEIGHT), 4, dtype='f1')
        self.trail_color_tex.filter = (moderngl.LINEAR, moderngl.LINEAR)
        self.fbo_trail = self.ctx.framebuffer(
            color_attachments=[self.trail_color_tex])

        # Bloom FBOs (half resolution)
        bw = config.WIDTH // config.BLOOM_DOWNSCALE
        bh = config.HEIGHT // config.BLOOM_DOWNSCALE
        self.bloom_tex_A = self.ctx.texture((bw, bh), 4, dtype='f1')
        self.bloom_tex_B = self.ctx.texture((bw, bh), 4, dtype='f1')
        self.bloom_tex_A.filter = (moderngl.LINEAR, moderngl.LINEAR)
        self.bloom_tex_B.filter = (moderngl.LINEAR, moderngl.LINEAR)
        self.fbo_bloom_A = self.ctx.framebuffer(
            color_attachments=[self.bloom_tex_A])
        self.fbo_bloom_B = self.ctx.framebuffer(
            color_attachments=[self.bloom_tex_B])

        # HUD texture (uploaded from pygame each frame)
        self.hud_tex = self.ctx.texture(
            (config.WIDTH, config.HEIGHT), 4, dtype='f1')
        self.hud_tex.filter = (moderngl.NEAREST, moderngl.NEAREST)

        # Create bloom quad at half resolution
        self.quad_bloom_A = create_fullscreen_quad(
            self.ctx, self.prog_bloom)
        self.quad_bloom_B = create_fullscreen_quad(
            self.ctx, self.prog_bloom)

        print("  [ENGINE] Render targets initialized")

    # -------------------------------------------------------------------
    # Simulation step
    # -------------------------------------------------------------------

    def _step_physarum(self, metrics):
        """Run the 3-pass Physarum compute pipeline.

        V2 metric mapping:
          GPU Clock    -> sensor angle + step size
          VRAM usage   -> sensor distance
          GPU Util     -> deposit amount + exploration rate
          Temperature  -> decay factor
          Fan speed    -> wind bias
        """
        W, H = config.WIDTH, config.HEIGHT

        # V2: Clock speed drives BOTH step size AND sensor angle
        # High clocks = fast + wide sensing = chaotic expansion
        # Throttled clocks = slow + tight sensing = orderly contraction
        sensor_angle = remap(metrics['clock_speed'],
                             config.CLOCK_MIN, config.CLOCK_MAX,
                             config.SENSOR_ANGLE_COLD,
                             config.SENSOR_ANGLE_HOT)
        step_size = remap(metrics['clock_speed'],
                          config.CLOCK_MIN, config.CLOCK_MAX,
                          config.STEP_SIZE_MIN,
                          config.STEP_SIZE_MAX)

        # V2: VRAM usage drives sensor distance (stable, structural)
        sensor_dist = remap(metrics['memory_used_pct'],
                            config.MEM_MIN, config.MEM_MAX,
                            config.SENSOR_DIST_MIN,
                            config.SENSOR_DIST_MAX)

        # V2: GPU utilization drives deposit amount (immediate energy)
        deposit = remap(metrics['gpu_utilization'],
                        config.UTIL_MIN, config.UTIL_MAX,
                        config.DEPOSIT_MIN,
                        config.DEPOSIT_MAX)

        # V2: Temperature drives decay (slow thermal breathing)
        # Cold = fast fade (sparse), hot = slow fade (dense)
        decay = remap(metrics['temperature'],
                      config.TEMP_MIN, config.TEMP_MAX,
                      config.DECAY_COLD,
                      config.DECAY_HOT)

        # Wind from fan simulation (unchanged)
        fan_speed = metrics.get('simulated_fan_speed', 0.0)
        wind_bias = remap(fan_speed, 0.0, 100.0, 0.0,
                          config.WIND_BIAS_MAX)
        self.wind_angle += 0.002  # Slow rotation

        # V2: GPU utilization drives exploration rate
        exploration = remap(metrics['gpu_utilization'],
                            config.UTIL_MIN, config.UTIL_MAX,
                            config.EXPLORATION_RATE_MIN,
                            config.EXPLORATION_RATE_MAX)

        # Clear counter buffer
        self.counter_buf.clear()

        # --- Pass 1: Agent Move ---
        self.agent_buf.bind_to_storage_buffer(0)
        self.counter_buf.bind_to_storage_buffer(1)
        self.trail_A.bind_to_image(0, read=True, write=False)

        self.cs_move['width'] = W
        self.cs_move['height'] = H
        self.cs_move['numAgents'] = self.num_agents
        self.cs_move['sensorAngle'] = sensor_angle
        self.cs_move['sensorDist'] = sensor_dist
        self.cs_move['rotationAngle'] = config.ROTATION_ANGLE
        self.cs_move['stepSize'] = step_size
        self.cs_move['windBias'] = wind_bias
        self.cs_move['windAngle'] = self.wind_angle
        self.cs_move['time'] = self.frame * 0.016
        self.cs_move['explorationRate'] = exploration

        groups_x = (self.num_agents + 127) // 128
        self.cs_move.run(group_x=groups_x)

        # Memory barrier: ensure counter writes are visible
        self.ctx.memory_barrier()

        # --- Pass 2: Deposit ---
        self.counter_buf.bind_to_storage_buffer(1)
        self.trail_A.bind_to_image(0, read=True, write=False)
        self.trail_B.bind_to_image(1, read=False, write=True)

        self.cs_deposit['width'] = W
        self.cs_deposit['height'] = H
        self.cs_deposit['depositFactor'] = deposit * config.DEPOSIT_SCALE

        gx = (W + 31) // 32
        gy = (H + 31) // 32
        self.cs_deposit.run(group_x=gx, group_y=gy)
        self.ctx.memory_barrier()

        # --- Pass 3: Diffuse + Decay ---
        self.trail_B.bind_to_image(0, read=True, write=False)
        self.trail_A.bind_to_image(1, read=False, write=True)

        self.cs_diffuse['width'] = W
        self.cs_diffuse['height'] = H
        self.cs_diffuse['decayFactor'] = decay

        self.cs_diffuse.run(group_x=gx, group_y=gy)
        self.ctx.memory_barrier()

    # -------------------------------------------------------------------
    # Connection network (CPU-managed, GPU-rendered)
    # -------------------------------------------------------------------

    def _update_connections(self):
        """Sample agents, find nearby pairs, apply Hebbian learning.

        V2: Connection radius and max count are driven by power draw,
        making the neural layer respond independently from the trail layer.
        """
        if self.num_agents == 0:
            return

        # Read a sparse subsample of agent data from GPU
        sample_count = min(config.CONNECTION_SAMPLE_COUNT, self.num_agents)
        raw = self.agent_buf.read(size=sample_count * 16)
        agents = np.frombuffer(raw, dtype='f4').reshape(sample_count, 4)

        positions = agents[:, :2].copy()
        activations = agents[:, 3].copy()
        self.agent_activations[:sample_count] = activations

        # Use current smoothed connection parameters
        conn_radius = self.conn_radius_smoothed
        max_conn = int(self.conn_max_smoothed)

        # Fast radius neighbor search via scipy KDTree
        tree = cKDTree(positions)
        pairs = tree.query_pairs(r=conn_radius, output_type='ndarray')

        if len(pairs) == 0:
            self.num_connections = 0
            return

        # Filter out too-close pairs (< 3px) to avoid visual noise
        dx = positions[pairs[:, 0], 0] - positions[pairs[:, 1], 0]
        dy = positions[pairs[:, 0], 1] - positions[pairs[:, 1], 1]
        dists = np.sqrt(dx * dx + dy * dy)
        valid = dists > 3.0
        pairs = pairs[valid]

        if len(pairs) == 0:
            self.num_connections = 0
            return

        # Cap max connections (power-driven)
        if len(pairs) > max_conn:
            # Keep the ones with highest joint activation
            joint_act = (activations[pairs[:, 0]] *
                         activations[pairs[:, 1]])
            top_idx = np.argpartition(joint_act, -max_conn)[-max_conn:]
            pairs = pairs[top_idx]

        # Hebbian weight update (vectorized)
        act_i = activations[pairs[:, 0]]
        act_j = activations[pairs[:, 1]]
        both_active = ((act_i > config.ACTIVATION_THRESHOLD) &
                       (act_j > config.ACTIVATION_THRESHOLD))

        # Look up existing weights
        old_weights = self.connection_weights
        n_pairs = len(pairs)
        weights = np.full(n_pairs, 0.1, dtype='f4')
        old_w = np.zeros(n_pairs, dtype='f4')
        for k in range(n_pairs):
            key = (int(pairs[k, 0]), int(pairs[k, 1]))
            if key in old_weights:
                weights[k] = old_weights[key]
                old_w[k] = old_weights[key]

        # Strengthen co-active connections
        delta = config.HEBBIAN_ETA * act_i * act_j
        weights[both_active] = np.minimum(
            1.0, weights[both_active] + delta[both_active])

        # Spawn sparks when a connection crosses the strength threshold
        # This means two streams have bonded, not just agents passing by
        if self.spark_enabled:
            threshold = config.SPARK_WEIGHT_THRESHOLD
            crossed = (old_w < threshold) & (weights >= threshold)
            crossed_idx = np.where(crossed)[0]
            for k in crossed_idx:
                if self.num_sparks >= config.MAX_SPARK_PARTICLES:
                    break
                i, j = int(pairs[k, 0]), int(pairs[k, 1])
                mx = (positions[i, 0] + positions[j, 0]) * 0.5
                my = (positions[i, 1] + positions[j, 1]) * 0.5
                self._spawn_sparks(mx, my)

        # Decay all
        weights *= config.CONNECTION_DECAY

        # Prune weak
        keep = weights >= config.CONNECTION_MIN_WEIGHT
        pairs = pairs[keep]
        weights = weights[keep]

        # Store weights for next frame
        self.connection_weights = {}
        for k in range(len(pairs)):
            self.connection_weights[
                (int(pairs[k, 0]), int(pairs[k, 1]))] = float(weights[k])

        # Build connection buffer: pointA, pointB, weight, pulse
        n = len(pairs)
        self.num_connections = n

        if n > 0:
            conn_data = np.zeros((n, 6), dtype='f4')
            conn_data[:, 0] = positions[pairs[:, 0], 0]
            conn_data[:, 1] = positions[pairs[:, 0], 1]
            conn_data[:, 2] = positions[pairs[:, 1], 0]
            conn_data[:, 3] = positions[pairs[:, 1], 1]
            conn_data[:, 4] = weights
            conn_data[:, 5] = -1.0  # No pulse by default
            self.connection_vbo.write(conn_data.tobytes())

    def _update_pulses(self):
        """Advance signal pulses along connections, spawn new ones."""
        # Advance existing pulses
        new_pulses = []
        for conn_idx, progress, speed in self.pulses:
            progress += speed
            if progress < 1.0:
                new_pulses.append((conn_idx, progress, speed))

        # Spawn new pulses from highly active agents
        if (self.num_connections > 0 and
                len(new_pulses) < config.MAX_PULSES):
            sample = min(config.CONNECTION_SAMPLE_COUNT,
                         self.num_agents)
            for i in range(sample):
                act = self.agent_activations[i]
                if act > config.FIRING_THRESHOLD:
                    # Fire along a random strong connection
                    if (np.random.random() <
                            config.SPONTANEOUS_FIRE_PROB * 20):
                        if self.num_connections > 0:
                            ci = np.random.randint(self.num_connections)
                            speed = 1.0 / config.PULSE_DURATION
                            new_pulses.append((ci, 0.0, speed))
                            if len(new_pulses) >= config.MAX_PULSES:
                                break
                elif np.random.random() < config.SPONTANEOUS_FIRE_PROB:
                    # Spontaneous firing (rare)
                    if self.num_connections > 0:
                        ci = np.random.randint(self.num_connections)
                        speed = 1.0 / config.PULSE_DURATION
                        new_pulses.append((ci, 0.0, speed))
                        if len(new_pulses) >= config.MAX_PULSES:
                            break

        self.pulses = new_pulses

        # Update pulse progress in connection buffer
        if self.num_connections > 0 and len(self.pulses) > 0:
            raw = self.connection_vbo.read(
                size=self.num_connections * 24)
            conn_data = np.frombuffer(
                bytearray(raw), dtype='f4').reshape(-1, 6)
            conn_data[:, 5] = -1.0  # Reset all pulse values
            for conn_idx, progress, speed in self.pulses:
                if conn_idx < len(conn_data):
                    conn_data[conn_idx, 5] = progress
            self.connection_vbo.write(conn_data.tobytes())

    # -------------------------------------------------------------------
    # Spark particles
    # -------------------------------------------------------------------

    def _spawn_sparks(self, x, y):
        """Emit spark particles at the given position."""
        if not self.spark_enabled:
            return
        count = config.SPARK_COUNT_PER_FIRE
        for _ in range(count):
            if self.num_sparks >= config.MAX_SPARK_PARTICLES:
                break
            angle = np.random.uniform(0, 2 * np.pi)
            speed = config.SPARK_SPEED * np.random.uniform(0.5, 1.5)
            vx = math.cos(angle) * speed
            vy = math.sin(angle) * speed
            max_life = float(config.SPARK_LIFETIME_FRAMES)
            self.spark_particles[self.num_sparks] = [
                x, y, vx, vy, max_life, max_life]
            self.num_sparks += 1

    def _update_sparks(self):
        """Advance spark positions, decay life, compact dead particles."""
        if self.num_sparks == 0:
            return
        p = self.spark_particles[:self.num_sparks]
        # Move
        p[:, 0] += p[:, 2]  # x += vx
        p[:, 1] += p[:, 3]  # y += vy
        # Drag (slow down over time)
        p[:, 2] *= 0.95
        p[:, 3] *= 0.95
        # Decay life
        p[:, 4] -= 1.0
        # Compact: keep alive particles
        alive = p[:, 4] > 0.0
        alive_count = int(alive.sum())
        if alive_count < self.num_sparks:
            self.spark_particles[:alive_count] = p[alive]
            self.num_sparks = alive_count

    def _render_sparks(self):
        """Render spark particles as additive point sprites onto trail FBO."""
        if not self.spark_enabled or self.num_sparks == 0:
            return

        self.fbo_trail.use()
        self.ctx.enable(moderngl.PROGRAM_POINT_SIZE)
        self.ctx.blend_func = (moderngl.SRC_ALPHA, moderngl.ONE)

        # Build upload data: pos(2f) + life_ratio(1f)
        p = self.spark_particles[:self.num_sparks]
        upload = np.zeros((self.num_sparks, 3), dtype='f4')
        upload[:, 0] = p[:, 0]  # x
        upload[:, 1] = p[:, 1]  # y
        upload[:, 2] = p[:, 4] / p[:, 5]  # life / maxLife = ratio 0..1

        self.spark_vbo.write(upload.tobytes())

        agent_color = self._get_agent_color(self.color_temp_smoothed)
        spark_color = (
            min(1.0, agent_color[0] * 1.5 + 0.3),
            min(1.0, agent_color[1] * 1.5 + 0.3),
            min(1.0, agent_color[2] * 1.5 + 0.3),
        )

        self.prog_spark['resolution'] = (
            float(config.WIDTH), float(config.HEIGHT))
        self.prog_spark['baseSize'] = config.SPARK_SIZE
        self.prog_spark['sparkColor'] = spark_color

        self.vao_sparks.render(moderngl.POINTS, vertices=self.num_sparks)

        self.ctx.disable(moderngl.PROGRAM_POINT_SIZE)
        self.ctx.blend_func = (
            moderngl.SRC_ALPHA, moderngl.ONE_MINUS_SRC_ALPHA)

    # -------------------------------------------------------------------
    # Rendering
    # -------------------------------------------------------------------

    def _get_agent_color(self, t):
        """Compute agent color from smoothed temperature parameter t [0,1].

        Natural thermal ramp (no purple):
        Cold (t=0):    deep blue  (0.1,  0.2,  1.0)
        Cool (t=0.25): cyan       (0.1,  0.8,  1.0)
        Mid  (t=0.5):  white      (1.0,  1.0,  1.0)
        Warm (t=0.75): orange     (1.0,  0.55, 0.1)
        Hot  (t=1):    crimson    (1.0,  0.1,  0.05)
        """
        if t < 0.25:
            s = t * 4.0
            r = 0.1
            g = 0.2 + 0.6 * s
            b = 1.0
        elif t < 0.5:
            s = (t - 0.25) * 4.0
            r = 0.1 + 0.9 * s
            g = 0.8 + 0.2 * s
            b = 1.0
        elif t < 0.75:
            s = (t - 0.5) * 4.0
            r = 1.0
            g = 1.0  - 0.45 * s
            b = 1.0  - 0.9  * s
        else:
            s = (t - 0.75) * 4.0
            r = 1.0
            g = 0.55 - 0.45 * s
            b = 0.1  - 0.05 * s
        return (r, g, b)

    def _render_trail(self):
        """Render color-mapped trail to FBO."""
        self.fbo_trail.use()
        self.fbo_trail.clear(0.0, 0.0, 0.0, 1.0)

        agent_color = self._get_agent_color(self.color_temp_smoothed)
        # Highlight color: desaturated bright version
        highlight = (
            min(1.0, agent_color[0] + 0.5),
            min(1.0, agent_color[1] + 0.5),
            min(1.0, agent_color[2] + 0.3),
        )

        self.trail_A.use(location=0)
        self.prog_trail['trailMap'] = 0
        self.prog_trail['gamma'] = config.TRAIL_GAMMA
        self.prog_trail['agentColor'] = agent_color
        self.prog_trail['highlightColor'] = highlight
        self.prog_trail['bgNoiseEnabled'] = self.bg_noise_enabled
        self.prog_trail['bgNoiseIntensity'] = config.BG_NOISE_INTENSITY
        self.prog_trail['bgNoiseScale'] = self.bg_noise_scale
        self.prog_trail['bgNoiseTime'] = self.frame * 0.016

        self.quad_trail.render(moderngl.TRIANGLES)

    def _render_connections(self):
        """Render connection lines additively onto the trail FBO."""
        if self.num_connections == 0:
            return

        self.fbo_trail.use()

        # Additive blending for glowing lines
        self.ctx.blend_func = (moderngl.SRC_ALPHA, moderngl.ONE)

        # Connection color matches agent color but slightly brighter
        agent_color = self._get_agent_color(self.color_temp_smoothed)
        conn_color = (
            min(1.0, agent_color[0] * 1.3),
            min(1.0, agent_color[1] * 1.3),
            min(1.0, agent_color[2] * 1.3),
        )
        pulse_color = (1.0, 1.0, 1.0)  # White pulse

        self.prog_connections['resolution'] = (
            float(config.WIDTH), float(config.HEIGHT))
        self.prog_connections['lineWidth'] = config.CONNECTION_LINE_WIDTH
        self.prog_connections['connectionColor'] = conn_color
        self.prog_connections['pulseColor'] = pulse_color

        self.vao_connections.render(
            moderngl.TRIANGLES, instances=self.num_connections)

        # Restore normal blending
        self.ctx.blend_func = (
            moderngl.SRC_ALPHA, moderngl.ONE_MINUS_SRC_ALPHA)

    def _render_bloom(self):
        """GPU bloom: bright-pass + separable Gaussian blur."""
        if not self.bloom_enabled:
            return

        bw = config.WIDTH // config.BLOOM_DOWNSCALE
        bh = config.HEIGHT // config.BLOOM_DOWNSCALE

        # Pass 1: Bright-pass extraction to bloom_A
        self.fbo_bloom_A.use()
        self.fbo_bloom_A.clear(0.0, 0.0, 0.0, 1.0)

        self.trail_color_tex.use(location=0)
        self.prog_bloom['source'] = 0
        self.prog_bloom['direction'] = (0.0, 0.0)
        self.prog_bloom['threshold'] = self.bloom_threshold
        self.prog_bloom['intensity'] = self.bloom_intensity

        self.quad_bloom_A.render(moderngl.TRIANGLES)

        # Pass 2+3: Horizontal then vertical Gaussian blur
        for _ in range(config.BLOOM_BLUR_PASSES):
            # Horizontal blur: A -> B
            self.fbo_bloom_B.use()
            self.bloom_tex_A.use(location=0)
            self.prog_bloom['source'] = 0
            self.prog_bloom['direction'] = (1.0 / bw, 0.0)
            self.prog_bloom['threshold'] = 0.0
            self.prog_bloom['intensity'] = 1.0
            self.quad_bloom_B.render(moderngl.TRIANGLES)

            # Vertical blur: B -> A
            self.fbo_bloom_A.use()
            self.bloom_tex_B.use(location=0)
            self.prog_bloom['source'] = 0
            self.prog_bloom['direction'] = (0.0, 1.0 / bh)
            self.prog_bloom['threshold'] = 0.0
            self.prog_bloom['intensity'] = 1.0
            self.quad_bloom_A.render(moderngl.TRIANGLES)

    def _render_hud(self, metrics, complexity):
        """Render HUD via pygame, upload to GL texture."""
        if not self.hud_visible:
            return

        hud_surf = render_hud(
            metrics, complexity, self.fps, self.frame,
            self.num_agents, self.num_connections, len(self.pulses),
            extended=self.hud_extended)

        # Create full-screen RGBA surface with HUD at bottom
        full_surf = pygame.Surface(
            (config.WIDTH, config.HEIGHT), pygame.SRCALPHA)
        full_surf.fill((0, 0, 0, 0))
        hud_y = config.HEIGHT - hud_surf.get_height()
        full_surf.blit(hud_surf, (0, hud_y))

        # Upload to GL texture (RGBA, flip vertically for GL)
        raw = pygame.image.tostring(full_surf, 'RGBA', True)
        self.hud_tex.write(raw)

    def _composite_to_screen(self):
        """Final composite: trail + bloom + vignette + HUD -> screen."""
        self.ctx.screen.use()
        self.ctx.screen.clear(0.0, 0.0, 0.0, 1.0)

        self.trail_color_tex.use(location=0)
        self.bloom_tex_A.use(location=1)
        self.hud_tex.use(location=2)

        self.prog_composite['trailLayer'] = 0
        self.prog_composite['bloomLayer'] = 1
        self.prog_composite['hudLayer'] = 2
        self.prog_composite['vignetteStrength'] = config.VIGNETTE_STRENGTH
        self.prog_composite['vignetteRadius'] = config.VIGNETTE_RADIUS
        self.prog_composite['resolution'] = (
            float(config.WIDTH), float(config.HEIGHT))
        self.prog_composite['bloomEnabled'] = self.bloom_enabled
        self.prog_composite['hudEnabled'] = self.hud_visible
        self.prog_composite['chromaticEnabled'] = self.chromatic_enabled
        self.prog_composite['chromaticStrength'] = self.chromatic_strength
        self.prog_composite['grainEnabled'] = self.grain_enabled
        self.prog_composite['grainIntensity'] = config.FILM_GRAIN_INTENSITY
        self.prog_composite['time'] = self.frame * 0.016
        self.prog_composite['crtEnabled'] = self.crt_enabled
        self.prog_composite['crtCurvature'] = config.CRT_CURVATURE
        self.prog_composite['scanlineIntensity'] = config.SCANLINE_INTENSITY

        self.quad_composite.render(moderngl.TRIANGLES)

    # -------------------------------------------------------------------
    # Screenshot
    # -------------------------------------------------------------------

    def _save_screenshot(self):
        """Save current frame as PNG."""
        from PIL import Image
        raw = self.ctx.screen.read(components=3)
        img = Image.frombytes('RGB', (config.WIDTH, config.HEIGHT), raw)
        img = img.transpose(Image.FLIP_TOP_BOTTOM)
        path = os.path.join(
            config.SCREENSHOT_DIR,
            f"neural_mycelium_v2_{self.frame:06d}.png")
        img.save(path)
        print(f"  [SCREENSHOT] Saved: {path}")

    # -------------------------------------------------------------------
    # Event handling
    # -------------------------------------------------------------------

    def _handle_events(self):
        """Process pygame events."""
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                self.running = False
            elif event.type == pygame.KEYDOWN:
                key = event.key
                if key in (pygame.K_ESCAPE, pygame.K_q):
                    self.running = False
                elif key == pygame.K_SPACE:
                    self.paused = not self.paused
                elif key == pygame.K_f:
                    self.fullscreen = not self.fullscreen
                    if self.fullscreen:
                        pygame.display.set_mode(
                            (config.WIDTH, config.HEIGHT),
                            DOUBLEBUF | OPENGL | FULLSCREEN)
                    else:
                        pygame.display.set_mode(
                            (config.WIDTH, config.HEIGHT),
                            DOUBLEBUF | OPENGL)
                elif key == pygame.K_b:
                    self.bloom_enabled = not self.bloom_enabled
                elif key == pygame.K_c:
                    self.chromatic_enabled = not self.chromatic_enabled
                    print(f"  [ENGINE] Chromatic aberration: "
                          f"{'ON' if self.chromatic_enabled else 'OFF'}")
                elif key == pygame.K_g:
                    self.grain_enabled = not self.grain_enabled
                    print(f"  [ENGINE] Film grain: "
                          f"{'ON' if self.grain_enabled else 'OFF'}")
                elif key == pygame.K_t:
                    self.crt_enabled = not self.crt_enabled
                    print(f"  [ENGINE] CRT/Scanlines: "
                          f"{'ON' if self.crt_enabled else 'OFF'}")
                elif key == pygame.K_k:
                    self.spark_enabled = not self.spark_enabled
                    print(f"  [ENGINE] Spark particles: "
                          f"{'ON' if self.spark_enabled else 'OFF'}")
                elif key == pygame.K_n:
                    self.bg_noise_enabled = not self.bg_noise_enabled
                    print(f"  [ENGINE] Background noise: "
                          f"{'ON' if self.bg_noise_enabled else 'OFF'}")
                elif key == pygame.K_h:
                    if event.mod & pygame.KMOD_SHIFT:
                        self.hud_visible = not self.hud_visible
                    else:
                        self.hud_extended = not self.hud_extended
                elif key == pygame.K_s:
                    self._save_screenshot()

    # -------------------------------------------------------------------
    # Main loop
    # -------------------------------------------------------------------

    def run(self):
        """Main execution loop."""
        print("\n  [ENGINE] Neural-Mycelium Network starting...")
        print(f"  [ENGINE] Resolution: {config.WIDTH}x{config.HEIGHT}")
        print(f"  [ENGINE] Target FPS: {config.TARGET_FPS}")
        print(f"  [ENGINE] Initial agents: {self.num_agents:,}")
        print()

        while self.running:
            self._handle_events()

            if self.paused:
                self.clock.tick(config.TARGET_FPS)
                pygame.display.flip()
                continue

            # Read hardware metrics
            metrics = self.monitor.read()
            complexity = metrics['complexity']

            # --- V2: Temperature -> color (slow EMA) ---
            temp_t = remap(metrics['temperature'],
                           config.TEMP_MIN, config.TEMP_MAX, 0.0, 1.0)
            self.color_temp_smoothed = (
                self.color_temp_smoothed * (1.0 - config.COLOR_SMOOTHING)
                + temp_t * config.COLOR_SMOOTHING)

            # --- V2: CPU load -> agent count ---
            target_agents = int(remap(
                metrics['cpu_load'], 0.0, 100.0,
                float(config.AGENTS_MIN), float(config.AGENTS_MAX)))
            smooth = config.AGENT_COUNT_SMOOTHING
            self.num_agents = int(
                self.num_agents * (1.0 - smooth) + target_agents * smooth)
            self.num_agents = max(0, min(config.AGENTS_MAX, self.num_agents))

            # --- V2: Power draw -> connection parameters (smoothed) ---
            target_radius = remap(metrics['power_draw'],
                                  config.POWER_MIN, config.POWER_MAX,
                                  config.CONNECTION_RADIUS_MIN,
                                  config.CONNECTION_RADIUS_MAX)
            target_max_conn = remap(metrics['power_draw'],
                                    config.POWER_MIN, config.POWER_MAX,
                                    float(config.MAX_CONNECTIONS_MIN),
                                    float(config.MAX_CONNECTIONS_MAX))
            conn_smooth = config.CONNECTION_PARAM_SMOOTHING
            self.conn_radius_smoothed = (
                self.conn_radius_smoothed * (1.0 - conn_smooth)
                + target_radius * conn_smooth)
            self.conn_max_smoothed = (
                self.conn_max_smoothed * (1.0 - conn_smooth)
                + target_max_conn * conn_smooth)

            # --- Bloom driven by GPU utilization ---
            self.bloom_intensity = remap(
                metrics['gpu_utilization'],
                config.UTIL_MIN, config.UTIL_MAX,
                config.BLOOM_INTENSITY_MIN, config.BLOOM_INTENSITY_MAX)
            self.bloom_threshold = remap(
                metrics['gpu_utilization'],
                config.UTIL_MIN, config.UTIL_MAX,
                config.BLOOM_THRESHOLD_MIN, config.BLOOM_THRESHOLD_MAX)

            # --- Chromatic aberration driven by power draw ---
            self.chromatic_strength = remap(
                metrics['power_draw'],
                config.POWER_MIN, config.POWER_MAX,
                0.0, config.CHROMATIC_ABERRATION_STRENGTH)

            # --- Background noise scale driven by fan speed ---
            fan = metrics.get('simulated_fan_speed', 0.0)
            self.bg_noise_scale = remap(
                fan, 0.0, 100.0,
                config.BG_NOISE_SCALE_MIN, config.BG_NOISE_SCALE_MAX)

            # --- Simulation ---
            self._step_physarum(metrics)

            # Update connections at reduced frequency (expensive CPU op)
            if self.frame % config.CONNECTION_UPDATE_INTERVAL == 0:
                self._update_connections()

            self._update_pulses()
            self._update_sparks()

            # --- Rendering ---
            self._render_trail()
            self._render_connections()
            self._render_sparks()
            self._render_bloom()
            self._render_hud(metrics, complexity)
            self._composite_to_screen()

            # Display
            pygame.display.flip()
            self.clock.tick(config.TARGET_FPS)
            self.fps = self.clock.get_fps()
            self.frame += 1

            # Periodic status report
            if self.frame % 120 == 0:
                print(f"  [FRAME {self.frame}] FPS: {self.fps:.1f} | "
                      f"Agents: {self.num_agents:,} | "
                      f"Connections: {self.num_connections} | "
                      f"ConnR: {self.conn_radius_smoothed:.0f}px | "
                      f"Pulses: {len(self.pulses)} | "
                      f"Sparks: {self.num_sparks} | "
                      f"Temp: {metrics['temperature']:.1f}C | "
                      f"GPU: {metrics['gpu_utilization']:.0f}% | "
                      f"Power: {metrics['power_draw']:.0f}W",
                      flush=True)

        # Cleanup
        self.monitor.shutdown()
        pygame.quit()


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == '__main__':
    engine = NeuralMyceliumEngine()
    engine.run()
