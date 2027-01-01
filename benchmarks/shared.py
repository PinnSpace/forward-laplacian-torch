"""Exact solutions, CUDA graph capture and machine details shared by the benchmark scripts."""

import functools
import gc
import platform
import subprocess
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent
sys.path[:0] = [str(ROOT.parent), str(ROOT.parent / "examples")]


def vortex(x, speed, scale=1.0):
    # Galilean translation at unit convection. For speed zero, rescaling
    # pressure by scale gives a solution for every convection coefficient.
    a, b, t = x.unbind(1)
    a = a - speed * t
    decay = torch.exp(-0.2 * t)
    return torch.stack(
        [
            speed + torch.sin(a) * torch.cos(b) * decay,
            -torch.cos(a) * torch.sin(b) * decay,
            scale * 0.25 * (torch.cos(2 * a) + torch.cos(2 * b) - 2) * decay**2,
        ],
        1,
    )


def soliton(z: torch.Tensor, c=1.0) -> torch.Tensor:
    """Real and imaginary part of ``sech(x - c t) exp(i (c x + (1 - c^2) t / 2))``."""
    x, t = z[:, 0], z[:, 1]
    envelope, phase = 1 / torch.cosh(x - c * t), c * x + 0.5 * (1 - c**2) * t
    return torch.stack([envelope * torch.cos(phase), envelope * torch.sin(phase)], 1)


@functools.lru_cache(None)
def capture_stream():
    return torch.cuda.Stream()


def graph_call(fn, *, collect=False):
    stream = capture_stream() if collect else torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            fn()
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    # Collection of a previous CUDA graph during capture invalidates the stream.
    if collect:
        gc.collect()
    enabled = gc.isenabled()
    try:
        gc.disable()
        with torch.cuda.graph(graph, stream=stream):
            outputs = fn()
    finally:
        if enabled:
            gc.enable()

    def run():
        graph.replay()
        return outputs

    return run


def _nvidia_smi(fields: str) -> list[str] | None:
    try:
        cmd = ["nvidia-smi", f"--query-gpu={fields}", "--format=csv,noheader,nounits"]
        out = subprocess.run(cmd, capture_output=True, text=True, check=True, timeout=20).stdout
        return [v.strip() for v in out.splitlines()[0].split(",")]
    except (OSError, subprocess.SubprocessError, IndexError):
        return None


def cpu_name() -> str:
    if sys.platform == "win32":
        import winreg

        path = r"HARDWARE\DESCRIPTION\System\CentralProcessor\0"
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, path) as key:
            return winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
    if sys.platform.startswith("linux"):
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    return platform.processor()


def environment() -> dict:
    env = {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "os": f"{platform.system()} {platform.release()}",
        "cpu": cpu_name(),
        "threads": torch.get_num_threads(),
        "date": time.strftime("%Y-%m-%d"),
    }
    try:
        import psutil

        env["cpu_load_percent"] = psutil.cpu_percent(interval=3)
    except ImportError:
        env["cpu_load_percent"] = None
    if torch.cuda.is_available():
        env["gpu"], env["cuda"] = torch.cuda.get_device_name(0), torch.version.cuda
        if smi := _nvidia_smi("utilization.gpu,memory.used"):
            env["gpu_load_percent"], env["gpu_memory_used_mib"] = map(float, smi)
    if (env["cpu_load_percent"] or 0) > 25 or env.get("gpu_load_percent", 0) > 25:
        print("WARNING: the machine is busy; timings will be unreliable", file=sys.stderr)
    return env
