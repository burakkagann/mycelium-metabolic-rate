"""
GPU Monitor
===========
Reads GPU metrics via pynvml and CPU metrics via psutil.
Returns smoothed values via exponential moving average.
Handles errors gracefully -- never crashes the main loop.

Usage:
    monitor = GPUMonitor()
    metrics = monitor.read()
    # metrics dict keys:
    #   temperature, clock_speed, fan_speed, power_draw,
    #   gpu_utilization, memory_used_pct, cpu_load, complexity,
    #   simulated_fan_speed
"""
import warnings
warnings.filterwarnings('ignore', category=FutureWarning)

import pynvml
import psutil
import config


def remap(value, in_min, in_max, out_min, out_max):
    """Linear remap with clamping to output range."""
    t = max(0.0, min(1.0, (value - in_min) / (in_max - in_min + 1e-10)))
    return out_min + t * (out_max - out_min)


class GPUMonitor:
    """Reads and smooths hardware metrics from pynvml + psutil."""

    def __init__(self):
        pynvml.nvmlInit()
        self._handle = pynvml.nvmlDeviceGetHandleByIndex(0)
        self._smoothed = {}
        self._complexity_smoothed = 0.0
        self._fan_simulated = 0.0
        self._fan_on = False
        psutil.cpu_percent(interval=None)

        name = pynvml.nvmlDeviceGetName(self._handle)
        if isinstance(name, bytes):
            name = name.decode()
        print(f"  [GPU MONITOR] Device: {name}")

    def read(self):
        raw = self._read_raw()
        smoothed = self._apply_smoothing(raw)

        t_norm = remap(smoothed['temperature'],
                       config.TEMP_MIN, config.TEMP_MAX, 0.0, 1.0)
        self._complexity_smoothed = (
            self._complexity_smoothed * (1.0 - config.COMPLEXITY_SMOOTHING)
            + t_norm * config.COMPLEXITY_SMOOTHING
        )
        smoothed['complexity'] = max(0.0, min(1.0, self._complexity_smoothed))

        temp = smoothed['temperature']
        if not self._fan_on:
            if temp >= config.FAN_ON_TEMP:
                self._fan_on = True
        else:
            if temp < config.FAN_OFF_TEMP:
                self._fan_on = False

        if not self._fan_on:
            raw_fan = 0.0
        else:
            raw_fan = max(0.0, min(100.0,
                (temp - config.FAN_ON_TEMP)
                / (config.FAN_MAX_TEMP - config.FAN_ON_TEMP) * 100.0))

        self._fan_simulated = (
            self._fan_simulated * config.FAN_SMOOTHING
            + raw_fan * (1.0 - config.FAN_SMOOTHING)
        )
        smoothed['simulated_fan_speed'] = self._fan_simulated
        return smoothed

    def _read_raw(self):
        h = self._handle
        result = {}

        try:
            result['temperature'] = float(
                pynvml.nvmlDeviceGetTemperature(h, pynvml.NVML_TEMPERATURE_GPU))
        except pynvml.NVMLError:
            result['temperature'] = self._smoothed.get('temperature', 40.0)

        try:
            result['clock_speed'] = float(
                pynvml.nvmlDeviceGetClockInfo(h, pynvml.NVML_CLOCK_GRAPHICS))
        except pynvml.NVMLError:
            result['clock_speed'] = self._smoothed.get('clock_speed', 300.0)

        try:
            result['fan_speed'] = float(pynvml.nvmlDeviceGetFanSpeed(self._handle))
        except pynvml.NVMLError:
            result['fan_speed'] = self._smoothed.get('fan_speed', 0.0)

        try:
            result['power_draw'] = float(pynvml.nvmlDeviceGetPowerUsage(h)) / 1000.0
        except pynvml.NVMLError:
            result['power_draw'] = self._smoothed.get('power_draw', 30.0)

        try:
            util = pynvml.nvmlDeviceGetUtilizationRates(h)
            result['gpu_utilization'] = float(util.gpu)
        except pynvml.NVMLError:
            result['gpu_utilization'] = self._smoothed.get('gpu_utilization', 0.0)

        try:
            mem_info = pynvml.nvmlDeviceGetMemoryInfo(h)
            result['memory_used_pct'] = (
                float(mem_info.used) / float(mem_info.total) * 100.0)
        except pynvml.NVMLError:
            result['memory_used_pct'] = self._smoothed.get('memory_used_pct', 15.0)

        try:
            result['cpu_load'] = float(psutil.cpu_percent(interval=None))
        except (AttributeError, TypeError):
            result['cpu_load'] = self._smoothed.get('cpu_load', 10.0)

        return result

    def _apply_smoothing(self, raw):
        alpha = 1.0 - config.METRIC_SMOOTHING
        for key, value in raw.items():
            if key in self._smoothed:
                self._smoothed[key] = (
                    self._smoothed[key] * config.METRIC_SMOOTHING
                    + value * alpha)
            else:
                self._smoothed[key] = value
        return dict(self._smoothed)

    def shutdown(self):
        try:
            pynvml.nvmlShutdown()
        except pynvml.NVMLError:
            pass
