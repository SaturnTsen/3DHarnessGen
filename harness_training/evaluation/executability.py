"""Extract the Blender code of a reply and check whether it runs.

The rules follow the 3DCodePerception RL reward (rl/reward.py and reward/script_runner.py):
one fresh Blender process clears the scene, runs the code, exports the mesh with
export_mesh.py and renders the views with render.py. The script time limit covers the
generated script only: once mesh.npz exists, rendering gets its own time limit.
"""

from __future__ import annotations

from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
import os
from pathlib import Path
import re
import signal
import subprocess
from typing import TYPE_CHECKING, Literal, get_args

from harness_training.config import ExecutabilityConfig

if TYPE_CHECKING:
    from collections.abc import Callable

# ok: ran and exported valid geometry; execution_error: raised or exited before the export;
# timeout: the script or the rendering exceeded its time limit; invalid_geometry: export_mesh.py
# rejected the geometry; render_error: valid geometry was exported but not every view was rendered;
# no_code: the reply was cut off while thinking, so it has no answer.
RunStatus = Literal["ok", "execution_error", "timeout", "invalid_geometry", "render_error", "no_code"]
RUN_STATUSES: tuple[RunStatus, ...] = get_args(RunStatus)
# Statuses whose code ran to the end without raising.
RUNNABLE: frozenset[RunStatus] = frozenset({"ok", "invalid_geometry", "render_error"})

CODE_BLOCK = re.compile(r"```python\s*\n(.*?)```", re.DOTALL)
THINK_END = "</think>"
EXPORT_MESH = Path(__file__).with_name("export_mesh.py")
RENDER = Path(__file__).with_name("render.py")
CLEAR_SCENE = 'import bpy; bpy.ops.object.select_all(action="SELECT"); bpy.ops.object.delete(use_global=False)'
# Exit code of export_mesh.py on invalid geometry.
INVALID_GEOMETRY_EXIT_CODE = 3


def extract_code(response: str, thinking: bool) -> str | None:
    """The script of a reply: its single ```python block, or the whole answer otherwise.

    With thinking, only the text after </think> is the answer; without </think> the reply
    was cut off while reasoning and has no code.
    """
    if thinking:
        _, end, answer = response.partition(THINK_END)
        if not end:
            return None
    else:
        answer = response
    blocks = CODE_BLOCK.findall(answer)
    return blocks[0] if len(blocks) == 1 else answer


def render_paths(directory: Path, config: ExecutabilityConfig) -> list[Path]:
    return [directory / "renders" / f"view_{index}.png" for index in range(len(config.render.azimuths))]


def run_script(code: str, directory: Path, config: ExecutabilityConfig) -> RunStatus:
    """Run code in a fresh Blender process inside directory and classify the outcome."""
    directory.mkdir(parents=True, exist_ok=True)
    script = directory / "response.py"
    script.write_text(code)
    mesh = directory / "mesh.npz"
    render = config.render
    command = [
        str(config.blender), "--background", "--factory-startup", "--threads", str(config.blender_threads),
        "--python-exit-code", "1", "--python-expr", CLEAR_SCENE,
        "--python", str(script), "--python", str(EXPORT_MESH), "--python", str(RENDER),
        "--", str(mesh), "--render-dir", str(directory / "renders"),
        "--engine", render.engine, "--device", render.device,
        "--samples", str(render.samples), "--resolution", str(render.resolution),
        "--azimuths", *(str(azimuth) for azimuth in render.azimuths),
    ]
    with (directory / "blender.log").open("w") as log:
        process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, cwd=directory,
                                   start_new_session=True, env=os.environ | {"CUDA_VISIBLE_DEVICES": render.gpus})
        try:
            process.wait(config.script_timeout)
        except subprocess.TimeoutExpired:
            if not mesh.exists():
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()
                return "timeout"
            try:
                process.wait(render.timeout)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()
                return "timeout"
    if process.returncode == INVALID_GEOMETRY_EXIT_CODE:
        return "invalid_geometry"
    if not mesh.exists():
        return "execution_error"
    if process.returncode != 0 or not all(path.exists() for path in render_paths(directory, config)):
        return "render_error"
    return "ok"


def check_response(response: str, directory: Path, config: ExecutabilityConfig, thinking: bool) -> RunStatus:
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "response.txt").write_text(response)
    code = extract_code(response, thinking)
    status: RunStatus = "no_code" if code is None else run_script(code, directory, config)
    (directory / "status.txt").write_text(status + "\n")
    return status


def check_responses(responses: list[tuple[str, Path]], config: ExecutabilityConfig, thinking: bool,
                    advance: Callable[[], None]) -> list[RunStatus]:
    """Check replies concurrently, at most max_parallel Blender processes at once.

    advance is called once per finished reply, in completion order; results keep reply order.
    """
    with ThreadPoolExecutor(config.max_parallel) as pool:
        futures = [pool.submit(check_response, reply, run_dir, config, thinking) for reply, run_dir in responses]
        for _ in as_completed(futures):
            advance()
        return [future.result() for future in futures]


def summarize(statuses: list[RunStatus]) -> dict[str, float]:
    """Metrics without the eval_ prefix: executability, runnable and the share of each status."""
    if not statuses:
        raise ValueError("No validation samples were checked for executability")
    counts = Counter(statuses)
    total = len(statuses)
    metrics = {
        "executability": counts["ok"] / total,
        "runnable": sum(counts[status] for status in RUNNABLE) / total,
        "exec_samples": float(total),
    }
    metrics.update({f"exec_{status}": counts[status] / total for status in RUN_STATUSES})
    return metrics
