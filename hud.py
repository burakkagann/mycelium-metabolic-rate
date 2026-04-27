"""
Neural-Mycelium HUD Overlay
============================
Medical-monitor-style vital signs rendered to a pygame surface,
then uploaded as a GL texture for compositing.
Adapted from _backup_particles/rendering.py.
"""
import math
from collections import deque
import numpy as np
import pygame
import config


# ---------------------------------------------------------------------------
# Cache state
# ---------------------------------------------------------------------------

_hud_surf = None
_hud_font = None
_hud_font_small = None

_SPARK_LEN = 360
_SPARK_SAMPLE_INTERVAL = 10  # Record every 10th frame (~60s visible at 60 FPS)
_spark_temp = deque(maxlen=_SPARK_LEN)
_spark_power = deque(maxlen=_SPARK_LEN)
_spark_gpu = deque(maxlen=_SPARK_LEN)
_spark_cpu = deque(maxlen=_SPARK_LEN)


def _get_fonts():
    global _hud_font, _hud_font_small
    if _hud_font is None:
        _hud_font = pygame.font.SysFont('consolas', config.HUD_FONT_SIZE)
        _hud_font_small = pygame.font.SysFont(
            'consolas', config.HUD_FONT_SIZE - 2)
    return _hud_font, _hud_font_small


def _get_surface(extended):
    global _hud_surf
    h = (config.HUD_HEIGHT_EXTENDED if extended
         else config.HUD_HEIGHT_COMPACT)
    if _hud_surf is None or _hud_surf.get_height() != h:
        _hud_surf = pygame.Surface(
            (config.WIDTH, h), pygame.SRCALPHA)
    return _hud_surf


def _norm(value, vmin, vmax):
    return max(0.0, min(1.0, (value - vmin) / (vmax - vmin + 1e-10)))


def _temp_gradient_color(t_norm):
    t = max(0.0, min(1.0, t_norm))
    if t < 0.33:
        s = t / 0.33
        return (int(30 * (1 - s)), int(80 + 140 * s), int(200 + 55 * s))
    elif t < 0.66:
        s = (t - 0.33) / 0.33
        return (int(220 * s), int(220 - 40 * s), int(255 * (1 - s)))
    else:
        s = (t - 0.66) / 0.34
        return (int(220 + 35 * s), int(180 * (1 - s * 0.6)),
                int(40 + 80 * s))


def _draw_arc_gauge(surface, cx, cy, radius, value_norm,
                    segments=72, width=3):
    for i in range(segments):
        t = i / segments
        angle1 = math.radians(210 - t * 240)
        angle2 = math.radians(210 - (t + 1.0 / segments) * 240)
        x1 = cx + radius * math.cos(angle1)
        y1 = cy - radius * math.sin(angle1)
        x2 = cx + radius * math.cos(angle2)
        y2 = cy - radius * math.sin(angle2)

        if t <= value_norm:
            r, g, b = _temp_gradient_color(t)
            alpha = 220
        else:
            r, g, b = 30, 40, 35
            alpha = 70
        pygame.draw.line(surface, (r, g, b, alpha),
                         (int(x1), int(y1)), (int(x2), int(y2)), width)

    if value_norm > 0.005:
        needle_deg = 210 - value_norm * 240
        na = math.radians(needle_deg)
        nx1 = cx + (radius - 7) * math.cos(na)
        ny1 = cy - (radius - 7) * math.sin(na)
        nx2 = cx + (radius + 5) * math.cos(na)
        ny2 = cy - (radius + 5) * math.sin(na)
        pygame.draw.line(surface, (255, 255, 255, 240),
                         (int(nx1), int(ny1)), (int(nx2), int(ny2)), 2)


def _draw_breathing_rings(surface, cx, cy, complexity, frame, accent):
    rc = min(255, int(accent[0] + (255 - accent[0]) * complexity))
    gc = max(0, int(accent[1] * (1 - complexity * 0.6)))
    bc = max(0, int(accent[2] * (1 - complexity * 0.8)))

    for ring_idx in range(4):
        phase_offset = ring_idx * 0.8
        breath = math.sin(frame * 0.05 + phase_offset) * 0.35 + 0.65
        base = 5 + ring_idx * 5
        r = base + (12 * complexity * breath)
        r_int = max(3, int(r))
        alpha = max(40, 220 - ring_idx * 50)
        ring_w = 2 if ring_idx == 0 else 1
        pygame.draw.circle(surface, (rc, gc, bc, alpha),
                           (cx, cy), r_int, ring_w)
    pygame.draw.circle(surface, (*accent, 180), (cx, cy), 2)


def _draw_vbar(surface, x, y, w, h, value_norm, color,
               label_text, value_text, font_small):
    vn = max(0.0, min(1.0, value_norm))
    pygame.draw.rect(surface, (25, 30, 28, 90), (x, y, w, h))
    fill_h = max(1, int(h * vn))
    fill_y = y + h - fill_h

    for row in range(fill_h):
        row_t = row / max(1, fill_h - 1)
        row_alpha = int(100 + 120 * row_t)
        pygame.draw.line(surface, (*color, row_alpha),
                         (x + 1, fill_y + fill_h - 1 - row),
                         (x + w - 1, fill_y + fill_h - 1 - row))

    pygame.draw.rect(surface, (*color, 50), (x, y, w, h), 1)
    tick_y = fill_y
    pygame.draw.line(surface, (*color, 220),
                     (x - 3, tick_y), (x + w + 3, tick_y), 1)

    val_surf = font_small.render(value_text, True, color)
    val_x = x + (w - val_surf.get_width()) // 2
    surface.blit(val_surf, (val_x, y - 14))

    lbl_surf = font_small.render(label_text, True, config.HUD_DIM_COLOR)
    lbl_x = x + (w - lbl_surf.get_width()) // 2
    surface.blit(lbl_surf, (lbl_x, y + h + 3))


def _draw_sparkline(surface, x, y, w, h, values, color,
                    fill=True, fixed_min=None, fixed_max=None):
    vals = list(values)
    if len(vals) < 2:
        return
    v_min = fixed_min if fixed_min is not None else min(vals)
    v_max = fixed_max if fixed_max is not None else max(vals)
    v_range = max(v_max - v_min, 0.01)
    n = len(vals)
    points = []
    for i, v in enumerate(vals):
        px = x + (i / (n - 1)) * w
        py = y + h - 1 - ((v - v_min) / v_range) * (h - 2)
        points.append((int(px), int(py)))

    if fill and len(points) >= 2:
        fill_pts = list(points) + [
            (points[-1][0], y + h), (points[0][0], y + h)]
        pygame.draw.polygon(surface, (*color, 30), fill_pts)
    pygame.draw.lines(surface, (*color, 160), False, points, 1)
    pygame.draw.circle(surface, (*color, 240), points[-1], 3)


def render_hud(metrics, complexity, fps, frame, num_agents,
               num_connections, num_pulses, extended=False):
    """Render HUD to a pygame SRCALPHA surface.

    Returns the surface (WIDTH x HUD_HEIGHT) for GL texture upload.
    """
    font, font_s = _get_fonts()
    hud = _get_surface(extended)
    hud.fill((0, 0, 0, 0))

    h = hud.get_height()
    accent = config.HUD_ACCENT_COLOR
    dim = config.HUD_DIM_COLOR
    bg_alpha = config.HUD_OPACITY
    margin = 20

    if frame % _SPARK_SAMPLE_INTERVAL == 0:
        _spark_temp.append(metrics['temperature'])
        _spark_power.append(metrics['power_draw'])
        _spark_gpu.append(metrics['gpu_utilization'])
        _spark_cpu.append(metrics['cpu_load'])

    # Background panel
    pygame.draw.rect(hud, (8, 12, 10, bg_alpha),
                     (0, 0, config.WIDTH, h))
    pygame.draw.line(hud, (*accent, 200),
                     (0, 0), (config.WIDTH, 0), 1)

    # Normalize metrics for HUD display (true 0-based ranges)
    temp_n = _norm(metrics['temperature'], 0.0, config.TEMP_MAX)
    clock_n = _norm(metrics['clock_speed'], 0.0, config.CLOCK_MAX)
    fan_n = _norm(metrics.get('simulated_fan_speed', metrics['fan_speed']),
                  0.0, 100.0)
    power_n = _norm(metrics['power_draw'], 0.0, config.POWER_MAX)
    gpu_n = _norm(metrics['gpu_utilization'], 0.0, 100.0)
    vram_n = _norm(metrics['memory_used_pct'], 0.0, 100.0)
    cpu_n = _norm(metrics['cpu_load'], 0.0, 100.0)

    # ZONE 1: Complexity Breathing Rings
    rings_cx = margin + 35
    rings_cy = h // 2
    _draw_breathing_rings(hud, rings_cx, rings_cy, complexity, frame, accent)

    comp_surf = font_s.render(f"{complexity:.2f}", True, dim)
    hud.blit(comp_surf,
             (rings_cx - comp_surf.get_width() // 2, rings_cy + 28))

    sep1_x = margin + 80
    pygame.draw.line(hud, (*accent, 60), (sep1_x, 6), (sep1_x, h - 6), 1)

    # ZONE 2: Seven Vertical Bar Meters
    bar_zone_x = sep1_x + 16
    bar_w = 28
    bar_h = h - 40
    bar_gap = 44
    bar_y = 20

    bar_defs = [
        (temp_n,  (200, 80, 60),   "TMP",
         f"{metrics['temperature']:.0f}C"),
        (clock_n, (180, 160, 60),  "CLK",
         f"{metrics['clock_speed']:.0f}"),
        (fan_n,   (60, 180, 160),  "FAN",
         f"{metrics.get('simulated_fan_speed', metrics['fan_speed']):.0f}%"),
        (power_n, (220, 140, 40),  "PWR",
         f"{metrics['power_draw']:.0f}W"),
        (gpu_n,   (100, 200, 80),  "GPU",
         f"{metrics['gpu_utilization']:.0f}%"),
        (vram_n,  (140, 120, 200), "MEM",
         f"{metrics['memory_used_pct']:.0f}%"),
        (cpu_n,   (80, 160, 200),  "CPU",
         f"{metrics['cpu_load']:.0f}%"),
    ]

    for i, (val_n, color, label, val_str) in enumerate(bar_defs):
        bx = bar_zone_x + i * bar_gap
        _draw_vbar(hud, bx, bar_y, bar_w, bar_h, val_n,
                   color, label, val_str, font_s)

    sep2_x = bar_zone_x + len(bar_defs) * bar_gap + 10
    pygame.draw.line(hud, (*accent, 60), (sep2_x, 6), (sep2_x, h - 6), 1)

    # ZONE 3: Digital Readouts
    readout_x = sep2_x + 16
    y0 = 10

    fps_color = accent if fps >= 55 else (255, 180, 40)
    fps_surf = font.render(f"{fps:.0f}", True, fps_color)
    hud.blit(fps_surf, (readout_x, y0))
    fps_lbl = font_s.render("FPS", True, dim)
    hud.blit(fps_lbl, (readout_x + fps_surf.get_width() + 4, y0 + 2))

    agent_str = f"{num_agents // 1000}K"
    agt_surf = font.render(agent_str, True, accent)
    hud.blit(agt_surf, (readout_x, y0 + 20))
    agt_lbl = font_s.render("AGT", True, dim)
    hud.blit(agt_lbl, (readout_x + agt_surf.get_width() + 4, y0 + 22))

    conn_surf = font_s.render(f"conn:{num_connections}", True, dim)
    hud.blit(conn_surf, (readout_x, y0 + 42))

    pulse_surf = font_s.render(f"pulses:{num_pulses}", True, dim)
    hud.blit(pulse_surf, (readout_x, y0 + 56))

    # ZONE 4: Sparkline Charts (right side, extended mode only)
    if extended:
        sep3_x = readout_x + 120
        pygame.draw.line(hud, (*accent, 60),
                         (sep3_x, 6), (sep3_x, h - 6), 1)

        spark_x = sep3_x + 12
        spark_w = config.WIDTH - spark_x - margin
        num_charts = 4
        spark_gap = 3
        total_gaps = (num_charts - 1) * spark_gap
        spark_h = (h - 12 - total_gaps) // num_charts
        spark_y_start = 6

        spark_defs = [
            (_spark_temp, (200, 80, 60), "TMP",
             0.0, config.TEMP_MAX),
            (_spark_power, (220, 140, 40), "PWR",
             0.0, config.POWER_MAX),
            (_spark_gpu, (100, 200, 80), "GPU",
             0.0, 100.0),
            (_spark_cpu, (80, 160, 200), "CPU",
             0.0, 100.0),
        ]

        for idx, (history, color, label, rng_min, rng_max) in enumerate(
                spark_defs):
            sy = spark_y_start + idx * (spark_h + spark_gap)
            pygame.draw.rect(hud, (15, 20, 18, 80),
                             (spark_x, sy, spark_w, spark_h))
            pygame.draw.rect(hud, (*color, 40),
                             (spark_x, sy, spark_w, spark_h), 1)
            sl = font_s.render(label, True, (*color,))
            hud.blit(sl, (spark_x + 4, sy + 1))
            chart_x = spark_x + 36
            chart_w = spark_w - 40
            _draw_sparkline(hud, chart_x, sy + 2, chart_w,
                            spark_h - 4, history, color,
                            fixed_min=rng_min, fixed_max=rng_max)
    else:
        # Compact: right-aligned engine info
        engine_surf = font_s.render("ENGINE:PHYSARUM", True, dim)
        hud.blit(engine_surf,
                 (config.WIDTH - margin - engine_surf.get_width(), y0))
        conn_type = font_s.render("NET:HEBBIAN", True, dim)
        hud.blit(conn_type,
                 (config.WIDTH - margin - conn_type.get_width(), y0 + 16))

    return hud
