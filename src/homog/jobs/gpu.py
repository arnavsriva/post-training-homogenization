"""Which GPUs may run the 7-8B generation jobs (D-055).

The models run in bf16 on vLLM and are never quantized (CLAUDE.md). That rules out a GPU
- without bf16: vLLM runs bf16 only at compute capability 8.0 or higher (the T4 is 7.5), and
  fp16 would change the numerics of the distribution we measure;
- with too little memory: the bf16 weights alone take about 15-16 GB (7.30B parameters for
  Olmo 3 7B, D table; about 8B for Llama 3.1 8B), leaving no KV cache on a 16 GB T4.
The L4 (24 GB, 8.9) and the A100 (40/80 GB, 8.0) pass.
"""

from __future__ import annotations

import re
import shutil
import subprocess
from dataclasses import dataclass

MIN_MEMORY_MIB = 20_000  # nvidia-smi reports an L4 as 23034 MiB and a T4 as 15360 MiB
MIN_COMPUTE_CAPABILITY = 8.0


@dataclass(frozen=True)
class GpuInfo:
    name: str
    memory_mib: int | None
    compute_capability: float | None


def query_gpu() -> GpuInfo | None:
    """The first GPU nvidia-smi lists, or None on a CPU runtime."""
    exe = shutil.which("nvidia-smi")
    if exe is None:
        return None
    for fields in ("name,memory.total,compute_cap", "name,memory.total"):  # old drivers: no cap
        try:
            out = subprocess.run(
                [exe, f"--query-gpu={fields}", "--format=csv,noheader,nounits"],
                capture_output=True,
                text=True,
                timeout=20,
                check=True,
            ).stdout.strip()
        except (OSError, subprocess.SubprocessError):
            continue
        if out:
            return parse_gpu_line(out.splitlines()[0])
    return None


def parse_gpu_line(line: str) -> GpuInfo:
    parts = [p.strip() for p in line.split(",")]
    mem = int(parts[1]) if len(parts) > 1 and parts[1].isdigit() else None
    cap = None
    if len(parts) > 2:
        try:
            cap = float(parts[2])
        except ValueError:
            cap = None
    return GpuInfo(parts[0], mem, cap)


def large_model_check(gpu: GpuInfo | None) -> tuple[bool, str]:
    """(allowed, reason) for a 7-8B bf16 generation job on this GPU."""
    never = "fp16 or quantization would change the sampling distribution we measure"
    if gpu is None:
        return False, (
            "no GPU on this runtime: generation needs an L4 or A100 runtime "
            "(verification and metrics run here: notebooks/cpu_stage.ipynb)"
        )
    desc = f"{gpu.name} ({gpu.memory_mib} MiB, compute capability {gpu.compute_capability})"
    if re.search(r"\bT4\b", gpu.name, re.IGNORECASE):
        return False, (
            f"{desc} refused for 7-8B jobs: a T4 has no bf16 in vLLM (compute capability 7.5 < "
            f"8.0) and 16 GB, about what the bf16 weights alone take, so nothing is left for the "
            f"KV cache; {never}. Switch the runtime to L4 or A100."
        )
    if gpu.compute_capability is not None and gpu.compute_capability < MIN_COMPUTE_CAPABILITY:
        return False, (
            f"{desc} refused for 7-8B jobs: vLLM needs compute capability >= 8.0 for bf16; "
            f"{never}. Switch the runtime to L4 or A100."
        )
    if gpu.memory_mib is not None and gpu.memory_mib < MIN_MEMORY_MIB:
        return False, (
            f"{desc} refused for 7-8B jobs: under {MIN_MEMORY_MIB} MiB leaves too little room "
            f"for the KV cache next to about 15-16 GB of bf16 weights; {never}."
        )
    return True, f"{desc}: OK for 7-8B bf16 jobs"
