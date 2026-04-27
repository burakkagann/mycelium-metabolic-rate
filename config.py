"""
Neural-Mycelium Network Configuration
======================================
All simulation, metric mapping, and rendering parameters.
Physarum agent engine + connection network + trail visualization.

Each parameter includes:
  - What it controls visually
  - Which hardware metric drives it (v1/v2)
  - Experimental range to try
"""
import os

# ---------------------------------------------------------------------------
# Canvas
# ---------------------------------------------------------------------------

WIDTH = 1920                    # Screen width in pixels
HEIGHT = 1080                   # Screen height in pixels
TARGET_FPS = 60                 # Frame rate cap
SEED = 42                      # Random seed for reproducible agent spawn

# ---------------------------------------------------------------------------
# GPU Monitor -- Smoothing
# ---------------------------------------------------------------------------

# How much to smooth raw metric readings. Higher = smoother but slower response.
METRIC_SMOOTHING = 0.8          # Range: 0.5 (jittery) to 0.95 (very smooth)

# How slowly the derived "complexity" value tracks changes.
COMPLEXITY_SMOOTHING = 0.05     # Range: 0.005 (glacial) to 0.05 (responsive)

# ---------------------------------------------------------------------------
# GPU Metric Expected Ranges (RTX 5070Ti)
# Adjust these to match YOUR GPU's actual idle/load values.
# If the simulation feels unresponsive, your GPU might idle outside these ranges.
# ---------------------------------------------------------------------------

TEMP_MIN = 38.0                 # GPU temp at idle (C). Check with nvidia-smi.
TEMP_MAX = 60.0                 # GPU temp under load (C). Lower = more sensitive.

CLOCK_MIN = 1000.0              # GPU clock at idle (MHz)
CLOCK_MAX = 2600.0              # GPU clock at boost (MHz)

FAN_MIN = 0.0                   # Fan speed min (%)
FAN_MAX = 100.0                 # Fan speed max (%)

POWER_MIN = 30.0                # GPU power at idle (W)
POWER_MAX = 300.0               # GPU power at load (W)

UTIL_MIN = 10.0                 # GPU utilization floor (%)
UTIL_MAX = 100.0                # GPU utilization ceiling (%)

MEM_MIN = 15.0                  # VRAM usage floor (%)
MEM_MAX = 80.0                  # VRAM usage ceiling (%)

CPU_LOAD_MIN = 5.0              # CPU load floor (%)
CPU_LOAD_MAX = 80.0             # CPU load ceiling (%)

# ---------------------------------------------------------------------------
# Fan Simulation (RTX 5070Ti zero-fan mode workaround)
# The 5070Ti stops the fan below ~50C. This simulates fan behavior
# so the wind visual effect still works.
# ---------------------------------------------------------------------------

FAN_ON_TEMP = 50.0              # Fan spins up above this temp
FAN_OFF_TEMP = 45.0             # Fan stops below this temp (hysteresis)
FAN_MAX_TEMP = 80.0             # Fan reaches 100% at this temp
FAN_SMOOTHING = 0.93            # How smoothly simulated fan ramps. Range: 0.8-0.98

# ---------------------------------------------------------------------------
# Physarum Agent Engine
# These control the core Physarum sense-rotate-deposit behavior.
# ---------------------------------------------------------------------------

# How many agents are alive. More = denser trails, higher GPU load.
# v1: driven by VRAM. v2: driven by CPU load (0% = 0, 100% = 200K).
AGENTS_MIN = 0                  # Range: 0 to 50_000
AGENTS_MAX = 200_000            # Range: 100_000 to 500_000 (GPU dependent)
AGENTS_DEFAULT = 150_000        # Starting count before metrics kick in
AGENT_COUNT_SMOOTHING = 0.02    # How fast agent count changes. Range: 0.005-0.1

# How wide agents look left/right when sensing trails.
# Narrow = orderly parallel filaments. Wide = chaotic branching.
# v1: driven by GPU temperature. v2: driven by GPU clock speed.
SENSOR_ANGLE_COLD = 0.38        # ~22 deg. Range: 0.15 (laser straight) to 0.5
SENSOR_ANGLE_HOT = 1.17         # ~67 deg. Range: 0.8 (moderate) to 1.57 (90 deg)

# How far ahead agents sense trail concentration.
# Short = fine local detail. Long = sweeping large-scale patterns.
# v1: driven by CPU load. v2: driven by VRAM usage.
SENSOR_DIST_MIN = 7.0           # Range: 3.0 (tight clusters) to 12.0
SENSOR_DIST_MAX = 25.0          # Range: 15.0 (moderate) to 40.0 (huge arcs)

# How sharply agents turn when they detect a stronger trail to the side.
# Smaller = gentle curves. Larger = sharp angular turns.
ROTATION_ANGLE = 0.45           # ~26 deg. Range: 0.2 (smooth) to 0.8 (angular)

# How many pixels an agent moves per frame.
# Slow = dense, detailed trails. Fast = stretched, sweeping filaments.
# Driven by GPU clock speed.
STEP_SIZE_MIN = 0.3             # Range: 0.3 (crawling) to 1.2
STEP_SIZE_MAX = 1.5             # Range: 1.5 (moderate) to 4.0 (racing)

# How much pheromone an agent deposits on the trail map each frame.
# Low = ghostly faint trails. High = bold saturated trails.
# v1: driven by power draw. v2: driven by GPU utilization.
DEPOSIT_MIN = 3.0               # Range: 1.0 (barely visible) to 5.0
DEPOSIT_MAX = 15.0              # Range: 8.0 (moderate) to 30.0 (very bold)

# How fast trails fade each frame (multiplied by this factor).
# Lower = trails vanish quickly (sparse). Higher = trails linger (dense web).
# v1: driven by GPU utilization. v2: driven by GPU temperature.
DECAY_COLD = 0.88               # Range: 0.80 (very fast fade) to 0.92
DECAY_HOT = 0.97                # Range: 0.94 (moderate) to 0.99 (very persistent)

# Wind effect from fan. Pushes agent headings toward a rotating direction.
# Higher = agents visibly drift in one direction.
# Driven by simulated fan speed.
WIND_BIAS_MAX = 0.04            # Range: 0.0 (no wind) to 0.10 (strong drift)

# Probability each frame that an agent ignores trail sensing and walks randomly.
# Seeds new structures, prevents the simulation from converging to a static state.
# Driven by GPU utilization.
EXPLORATION_RATE_MIN = 0.01     # Range: 0.0 (no exploration) to 0.03
EXPLORATION_RATE_MAX = 0.08     # Range: 0.04 (mild chaos) to 0.20 (very chaotic)

# ---------------------------------------------------------------------------
# Connection Network
# These control the Hebbian "neural synapse" lines between nearby agents.
# ---------------------------------------------------------------------------

# How close agents must be (in pixels) to form a connection.
# Larger = more connections, denser web. Smaller = sparser, local-only.
# Driven by power draw (MIN to MAX).
CONNECTION_RADIUS_MIN = 15.0    # Low power. Range: 8-25
CONNECTION_RADIUS_MAX = 50.0    # High power. Range: 30-80

# Total connection cap for the entire system. Controls visual density of lines.
# Driven by power draw (MIN to MAX).
MAX_CONNECTIONS_MIN = 2_000     # Low power. Range: 500 to 5_000
MAX_CONNECTIONS_MAX = 12_000    # High power. Range: 5_000 to 20_000

# How often (in frames) to recompute the connection network. Higher = cheaper,
# but visible cadence on the connection layer.
CONNECTION_UPDATE_INTERVAL = 15 # Range: 5 (every-frame, expensive) to 30

# How smoothly the connection radius and max-count track power-draw changes.
# Lower = inertial / cinematic. Higher = snappy.
CONNECTION_PARAM_SMOOTHING = 0.02  # Range: 0.005 (glacial) to 0.1

# Visual width of connection lines, in pixels (passed as a uniform).
CONNECTION_LINE_WIDTH = 2.5     # Range: 1.0 (hairline) to 5.0 (chunky)

# How fast connections strengthen when both agents are active simultaneously.
# Higher = connections form faster. Lower = slower, more selective bonding.
HEBBIAN_ETA = 0.008             # Range: 0.002 (slow bonding) to 0.05 (instant)

# How fast connection weights decay each frame (multiplicative).
# Lower = connections die faster. Higher = connections persist longer.
CONNECTION_DECAY = 0.998        # Range: 0.990 (fast turnover) to 0.9995 (sticky)

# Connections below this weight get pruned. Higher = fewer but stronger lines.
CONNECTION_MIN_WEIGHT = 0.05    # Range: 0.01 (keep weak ones) to 0.15 (only strong)

# Both agents must exceed this activation to strengthen their connection.
# Lower = more connections fire. Higher = only the most active agents bond.
ACTIVATION_THRESHOLD = 0.3     # Range: 0.1 (easy bonding) to 0.6 (selective)

# How many agents to sample for connection search each update.
# Higher = more connections found, but more CPU cost.
CONNECTION_SAMPLE_COUNT = 2048  # Range: 512 (fast, sparse) to 4096 (dense, slower)

# ---------------------------------------------------------------------------
# Signal Pulses
# Bright dots that travel along connections, simulating neural firing.
# ---------------------------------------------------------------------------

# Max simultaneous pulses. More = more visual activity on connection lines.
MAX_PULSES = 500                # Range: 100 (calm) to 1000 (frenetic)

# How many frames it takes a pulse to travel from one end to the other.
# Lower = faster pulses. Higher = slower, more visible travel.
PULSE_DURATION = 30             # Range: 10 (fast zap) to 60 (slow crawl)

# How much activation the receiving agent gets when a pulse arrives.
PULSE_ACTIVATION_BOOST = 0.3   # Range: 0.1 (subtle) to 0.6 (strong cascade)

# Agent must exceed this activation level to fire a pulse.
# Lower = more frequent firing. Higher = rarer, more dramatic bursts.
FIRING_THRESHOLD = 0.7         # Range: 0.4 (frequent) to 0.9 (rare explosions)

# How fast agent activation decays each frame (multiplicative).
# Lower = activation fades quickly. Higher = agents stay excited longer.
ACTIVATION_DECAY = 0.985       # Range: 0.95 (quick cooldown) to 0.995 (lingering)

# Chance per frame per sampled agent to fire spontaneously (without stimulus).
# Creates random "sparks" that can cascade through the network.
SPONTANEOUS_FIRE_PROB = 0.0005 # Range: 0.0001 (rare) to 0.003 (frequent sparks)

# ---------------------------------------------------------------------------
# Trail Visualization
# These control how the raw trail data is mapped to colors on screen.
# ---------------------------------------------------------------------------

# How slowly agent color transitions between blue (cold) and red (hot).
# Lower = slower, more gradual color shifts over minutes.
COLOR_SMOOTHING = 0.003         # Range: 0.001 (glacial) to 0.02 (responsive)

# Gamma curve for trail brightness. Controls contrast between dim and bright trails.
# < 1.0 = boosts dim trails (more visible filaments).
# > 1.0 = darkens dim trails (only strong trails show, more contrast).
TRAIL_GAMMA = 1.5              # Range: 0.4 (very bright) to 1.5 (high contrast)

# Multiplier applied to the metric-driven deposit amount before it reaches the
# shader. Tunes overall trail brightness without rescaling the metric range.
DEPOSIT_SCALE = 0.1            # Range: 0.05 (faint) to 0.3 (very bold)

# ---------------------------------------------------------------------------
# Bloom Post-Processing
# Adds a soft glow around bright areas. Creates the "bioluminescent" feel.
# ---------------------------------------------------------------------------

BLOOM_ENABLED = True            # Toggle bloom on/off

# Bloom intensity and threshold are driven by GPU utilization.
# Idle = subtle haze, load = bright bioluminescent glow.
BLOOM_INTENSITY_MIN = 0.10      # Bloom intensity at idle
BLOOM_INTENSITY_MAX = 0.45      # Bloom intensity at full GPU load
BLOOM_THRESHOLD_MIN = 0.45      # Threshold at idle (selective, less glow)
BLOOM_THRESHOLD_MAX = 0.20      # Threshold at full load (more pixels glow)

# How many blur passes. More = softer, wider glow (diminishing returns past 3).
BLOOM_BLUR_PASSES = 2           # Range: 1 (sharp glow) to 4 (very soft)

# Bloom texture resolution divisor. Higher = cheaper but blockier glow.
BLOOM_DOWNSCALE = 4             # Range: 2 (sharp, expensive) to 8 (cheap, blocky)

# ---------------------------------------------------------------------------
# Chromatic Aberration
# Splits RGB channels radially for a lens-distortion / organic look.
# Strength is driven by power draw in the main loop.
# ---------------------------------------------------------------------------

CHROMATIC_ABERRATION_ENABLED = True
CHROMATIC_ABERRATION_STRENGTH = 0.01  # Range: 0.001 (subtle) to 0.01 (heavy)

# ---------------------------------------------------------------------------
# Film Grain
# Adds analog noise texture over the image. Subtle organic feel.
# ---------------------------------------------------------------------------

FILM_GRAIN_ENABLED = True
FILM_GRAIN_INTENSITY = 0.05         # Range: 0.01 (barely there) to 0.10 (heavy)

# ---------------------------------------------------------------------------
# CRT / Scanlines
# Barrel distortion + horizontal scan lines for a vintage lab monitor look.
# ---------------------------------------------------------------------------

CRT_ENABLED = False                 # Off by default -- distinctive look
CRT_CURVATURE = 0.05               # Range: 0.01 (subtle bend) to 0.10 (fisheye)
SCANLINE_INTENSITY = 0.08          # Range: 0.03 (faint lines) to 0.20 (heavy)

# ---------------------------------------------------------------------------
# Spark Particles
# Bright point sprites emitted when pulses fire. Adds visual energy.
# ---------------------------------------------------------------------------

SPARK_ENABLED = True
SPARK_WEIGHT_THRESHOLD = 0.2        # Connection weight that triggers sparks. Range: 0.3-0.8
SPARK_COUNT_PER_FIRE = 4            # Particles per pulse spawn. Range: 2-8
SPARK_LIFETIME_FRAMES = 30          # How many frames a spark lives. Range: 15-60
MAX_SPARK_PARTICLES = 2000          # Total particle cap. Range: 500-4000
SPARK_SPEED = 2.0                   # Initial velocity (pixels/frame). Range: 0.5-5.0
SPARK_SIZE = 6.0                    # Base point size in pixels. Range: 3.0-12.0

# ---------------------------------------------------------------------------
# Background Noise
# Faint animated texture in dark areas so the background isn't pure black.
# Noise scale is driven by fan speed for a wind-ripple feel.
# ---------------------------------------------------------------------------

BG_NOISE_ENABLED = True
BG_NOISE_INTENSITY = 0.03          # How bright the noise is. Range: 0.005-0.04
BG_NOISE_SCALE_MIN = 150.0          # Noise scale at zero fan. Range: 80-250
BG_NOISE_SCALE_MAX = 400.0          # Noise scale at full fan (finer ripples). Range: 200-600

# ---------------------------------------------------------------------------
# Vignette
# Darkens the edges of the screen for a cinematic / microscope look.
# ---------------------------------------------------------------------------

# How dark the edges get. 0 = no vignette, 1 = very heavy darkening.
VIGNETTE_STRENGTH = 0.9        # Range: 0.0 (off) to 0.8 (dramatic)

# How far from center the darkening starts (normalized, 1.0 = corner).
VIGNETTE_RADIUS = 0.85          # Range: 0.5 (tight spotlight) to 1.0 (subtle edges)

# ---------------------------------------------------------------------------
# HUD (Vital Signs Overlay)
# ---------------------------------------------------------------------------

HUD_OPACITY = 180               # Range: 100 (transparent) to 255 (solid)
HUD_HEIGHT_COMPACT = 90         # Compact HUD height in pixels
HUD_HEIGHT_EXTENDED = 140       # Taller to give sparkline charts more vertical space
HUD_FONT_SIZE = 13              # Range: 10 to 18
HUD_ACCENT_COLOR = (0, 220, 200)    # Teal accent for labels/values
HUD_DIM_COLOR = (100, 120, 115)     # Dimmed secondary text color

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
SHADER_DIR = os.path.join(SCRIPT_DIR, 'shaders')
SCREENSHOT_DIR = os.path.join(SCRIPT_DIR, 'screenshots')
os.makedirs(SCREENSHOT_DIR, exist_ok=True)
