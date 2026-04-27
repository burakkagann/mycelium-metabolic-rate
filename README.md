# Neural-Mycelium

[![Python](https://img.shields.io/badge/python-3.11%2B-blue)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Platform](https://img.shields.io/badge/platform-Windows%20%7C%20Linux-lightgrey)](#requirements)

> Neural growth driven by your GPU's heartbeat.

A real-time generative artwork in which a Physarum slime-mold simulation and a Hebbian connection network are wired directly into the host machine's vital signs. The GPU's own thermal state, clocks, utilization, and power draw shape the form, color, and density of the visual field — a self-referential feedback loop between the silicon and the image it produces.

Pixels2GenAI 2026 — Burak Kağan thesis project.

## Demo

![Neural-Mycelium V2 — bonded neural web](docs/neural_mycelium_v2_006800.png)

![Neural-Mycelium — early formation](docs/neural_mycelium_000300.png)

## Overview

Two layers run in lockstep:

1. **Physarum agent field** — up to 200,000 GPU agents sense, rotate, and deposit pheromone trails on a toroidal canvas. The sense-rotate-deposit loop is Jeff Jones's 2010 model (*"Characteristics of pattern formation and evolution in approximations of Physarum transport networks"*) implemented as three GLSL compute shaders.
2. **Hebbian connection network** — every 15 frames, a sparse subsample of agents is queried for spatial neighbors via a CPU-side k-d tree. Co-active pairs strengthen their synaptic weight (Hebb 1949: *cells that fire together wire together*); pulses travel along strong connections; threshold crossings emit spark particles. The connection layer renders as instanced glowing line quads on top of the trail field.

Hardware metrics drive every visual parameter via smoothed metric-to-visual maps:

| Metric | Drives |
|---|---|
| GPU temperature | Agent color (cool blue → hot crimson), trail decay |
| GPU utilization | Deposit amount, exploration rate, bloom intensity |
| GPU clock speed | Agent step size, sensor angle |
| GPU power draw | Connection radius, max connections, chromatic aberration |
| VRAM usage | Sensor distance |
| CPU load | Live agent count |
| Fan speed (simulated) | Wind bias, background noise scale |

Slow-changing metrics (temperature, VRAM) shape *structure*; fast-changing metrics (GPU util, CPU load) drive *dynamics*; power draw modulates the network layer independently. The result is a visual that *responds* to whatever else the machine is doing — an idle laptop produces sparse blue filaments; a stressed system erupts into a dense red web with pulsing connections.

## Features

- GPU-accelerated Physarum field via OpenGL 4.3 compute shaders (~60 FPS at 1920×1080 on RTX-class hardware)
- Hebbian connection network with signal pulses, spark emission, and weight-based pruning
- Live hardware-metric coupling via `pynvml` + `psutil`, EMA-smoothed
- Post-processing stack: GPU bloom, chromatic aberration, film grain, CRT scanlines, vignette, background noise — each toggleable at runtime
- Medical-monitor HUD with arc gauge, seven vertical bar meters, and 60-second sparkline charts
- Screenshot capture to a local `screenshots/` directory
- Fullscreen toggle, pause/resume, all aesthetic toggles bound to single-letter keys

## Requirements

- **Python 3.11+**
- **NVIDIA GPU** with OpenGL 4.3+ compute shader support and recent drivers (`pynvml` requires the NVIDIA Management Library that ships with the driver)
- **Windows 10/11** (primary tested platform). Linux with NVIDIA proprietary drivers should work but is untested. **macOS is not supported** — no NVML, no OpenGL 4.3 compute shaders.
- ~1 GB VRAM at default 1920×1080 / 200K agents; ~50 W idle GPU power, scaling with util

Tested on Windows 10 + RTX 5070 Ti.

## Installation

```bash
git clone https://github.com/burakkagann/mycelium-metabolic-rate.git
cd mycelium-metabolic-rate
```

Create a virtual environment and install dependencies:

**Windows (PowerShell):**
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

**Linux / macOS:**
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Usage

```bash
python main.py
```

The window opens at the resolution defined in `config.py` (default 1920×1080). The simulation begins immediately — give the GPU monitor a few seconds to populate its EMA buffers before the visuals stabilize.

## Controls

| Key | Action |
|---|---|
| `ESC` / `Q` | Quit |
| `SPACE` | Pause / Resume |
| `F` | Toggle fullscreen |
| `B` | Toggle bloom |
| `C` | Toggle chromatic aberration |
| `G` | Toggle film grain |
| `T` | Toggle CRT / scanlines |
| `K` | Toggle spark particles |
| `N` | Toggle background noise |
| `H` | Toggle extended HUD (sparkline charts) |
| `Shift + H` | Hide / show HUD entirely |
| `S` | Save screenshot to `screenshots/` |

Agent count is fully driven by CPU load and is not user-adjustable at runtime; tune `AGENTS_MAX` in `config.py` to change the ceiling.

## Configuration

All tunable parameters live in [config.py](config.py) with inline comments documenting the visual effect, the driving metric, and the tested experimental range for each. The most useful knobs:

| Constant | Purpose |
|---|---|
| `WIDTH`, `HEIGHT`, `TARGET_FPS` | Render resolution and frame cap |
| `TEMP_MIN`, `TEMP_MAX` | Idle/load GPU temperature range — **set these to match `nvidia-smi` on your card** |
| `CLOCK_MIN`, `CLOCK_MAX` | Idle/boost GPU clock range (MHz) |
| `POWER_MIN`, `POWER_MAX` | Idle/load GPU power draw (W) |
| `AGENTS_MIN`, `AGENTS_MAX` | Floor and ceiling for the CPU-load-driven agent count |
| `SENSOR_ANGLE_COLD/HOT`, `STEP_SIZE_MIN/MAX` | Agent steering character (orderly vs. chaotic) |
| `DECAY_COLD/HOT` | Trail persistence (sparse vs. dense web) |
| `CONNECTION_RADIUS_MIN/MAX` | How aggressively agents form synaptic links |
| `BLOOM_INTENSITY_MIN/MAX`, `BLOOM_THRESHOLD_MIN/MAX` | Glow response curve to GPU utilization |
| `VIGNETTE_STRENGTH`, `CRT_CURVATURE`, `FILM_GRAIN_INTENSITY` | Cinematic post-fx |

## Architecture

| Module | Responsibility |
|---|---|
| [main.py](main.py) | Engine class, render loop, event handling, metric → uniform wiring |
| [config.py](config.py) | All simulation, mapping, and rendering constants |
| [gpu_monitor.py](gpu_monitor.py) | `pynvml` + `psutil` reads, EMA smoothing, fan simulation, complexity derivation |
| [hud.py](hud.py) | Medical-monitor pygame surface (gauges, bars, sparklines) uploaded as a GL texture per frame |
| [shaders/physarum_move.glsl](shaders/physarum_move.glsl) | Compute: sense → rotate → step |
| [shaders/physarum_deposit.glsl](shaders/physarum_deposit.glsl) | Compute: atomic counter → trail texture |
| [shaders/physarum_diffuse.glsl](shaders/physarum_diffuse.glsl) | Compute: 3×3 blur + decay |
| [shaders/trail_render.glsl](shaders/trail_render.glsl) | Color-map the R16F trail texture |
| [shaders/connection_render.glsl](shaders/connection_render.glsl) | Instanced glowing line quads with optional pulse |
| [shaders/spark_render.glsl](shaders/spark_render.glsl) | Additive point-sprite particles |
| [shaders/bloom.glsl](shaders/bloom.glsl) | Bright-pass + separable Gaussian blur |
| [shaders/composite.glsl](shaders/composite.glsl) | Trail + bloom + vignette + grain + chromatic + CRT + HUD |

Execution model: single-threaded Python on the CPU; all per-pixel and per-agent work runs on the GPU via `moderngl`. The connection update is the only CPU hot path (scipy k-d tree, every 15 frames).

## Known Quirks & Limitations

- **GPU range tuning required.** The default `TEMP_MIN/MAX`, `CLOCK_MIN/MAX`, `POWER_MIN/MAX` are calibrated for an RTX 5070 Ti. On other cards, idle/load values fall outside these ranges and the simulation feels unresponsive — read your card's actual idle and stressed values with `nvidia-smi` and update `config.py`.
- **NVIDIA-only.** The hardware monitor uses `pynvml`. AMD and Intel Arc are not supported.
- **5070 Ti zero-fan workaround.** The 5070 Ti stops its fan below ~50°C, so the wind effect would never engage. Fan speed is *simulated* from temperature with hysteresis (see `FAN_ON_TEMP` / `FAN_OFF_TEMP` / `FAN_MAX_TEMP` in `config.py`). Other cards with always-on fans will feel slightly different.
- **Connection update cadence.** The Hebbian network rebuilds every 15 frames on the CPU via scipy k-d tree. On slow CPUs this cadence becomes visible as a faint pulse in the connection layer; lower `CONNECTION_SAMPLE_COUNT` if it's a problem.
- **No CLI args.** Resolution, monitor, and all parameters are edited in `config.py` and read once at launch.
- **Agent count is metric-driven.** There is no manual override for live agent count — it's a continuous function of CPU load. Adjust `AGENTS_MAX` in `config.py` to change the ceiling.
- **Single-monitor.** Multi-monitor selection is not implemented; pygame uses the OS default display.

## License & Credits

MIT — see [LICENSE](LICENSE).

Foundational work this engine builds on:
- Jeff Jones (2010), *Characteristics of pattern formation and evolution in approximations of Physarum transport networks* — the sense-rotate-deposit agent model.
- Donald O. Hebb (1949), *The Organization of Behavior* — the synaptic plasticity rule that strengthens co-active connections.

Built as part of the **Pixels2GenAI 2026** thesis exhibition.
