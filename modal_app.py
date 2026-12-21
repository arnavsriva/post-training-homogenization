"""The Modal share of the queue (D-072, D-075, D-076).

Run with the `modal` CLI (its own Python; the project's .venv does not take the Modal SDK, see
requirements-modal.txt). The logic lives in homog.modal_share and homog.sync; this file only
declares the image, Volumes and functions.

    modal run modal_app.py::plan              # projected dollars and admission, spends nothing
    modal run modal_app.py::check             # the image's pins and Llama 3.1 access (CPU)
    modal run modal_app.py::test              # the test job (configs/modal.yaml `test`)
    modal deploy modal_app.py                 # then:
    modal run modal_app.py::launch            # admit and spawn the share on the deployed app
    modal app stop homog                      # stop everything (finished shards stay)

The image installs requirements-colab.txt, the pins Colab installs, on Colab's Python. Each job
runs the unchanged stage CLI (`python -m homog.generate ... --keep-cache`) with the output
Volume as its output root. The model cache Volume holds the Hub checkpoints and datasets, each
downloaded once. HF_TOKEN comes from the Modal secret.
"""

from __future__ import annotations

import json
from pathlib import Path

import modal
import yaml

HERE = Path(__file__).resolve().parent
REPO = Path("/repo")  # the repo inside the containers
OUT = Path("/outputs")
MODELS = Path("/models")
# Locally the configs sit beside this file; in a container this file is imported from /root and
# the configs are the copy the image mounts under /repo.
_CONFIGS = HERE / "configs" if (HERE / "configs").is_dir() else REPO / "configs"
CFG = yaml.safe_load((_CONFIGS / "modal.yaml").read_text(encoding="utf-8"))

image = (
    modal.Image.debian_slim(python_version=CFG["python_version"])
    .add_local_file(HERE / "requirements-verify.txt", "/reqs/requirements-verify.txt", copy=True)
    .add_local_file(HERE / "requirements.txt", "/reqs/requirements.txt", copy=True)
    .add_local_file(HERE / "requirements-colab.txt", "/reqs/requirements-colab.txt", copy=True)
    .run_commands("pip install --no-cache-dir -r /reqs/requirements-colab.txt")
    .env(
        {
            "HF_HOME": str(MODELS / "hf"),
            "HOMOG_PLATFORM": "modal",
            "PYTHONPATH": str(REPO / "src"),
            "PYTHONUNBUFFERED": "1",
            "TOKENIZERS_PARALLELISM": "false",
        }
    )
    .add_local_dir(HERE / "src", str(REPO / "src"), ignore=["**/__pycache__", "**/*.pyc"])
    .add_local_dir(HERE / "configs", str(REPO / "configs"))
    .add_local_file(HERE / "pyproject.toml", str(REPO / "pyproject.toml"))
)

out_vol = modal.Volume.from_name(CFG["output_volume"], create_if_missing=True)
model_vol = modal.Volume.from_name(CFG["model_volume"], create_if_missing=True)
hf_secret = modal.Secret.from_name(CFG["hf_secret"])
app = modal.App(CFG["app_name"], image=image)

GPU = CFG["gpu_container"]
CPU = CFG["cpu_container"]
cpu_kw = {"cpu": CPU["cpu"], "memory": int(CPU["memory_gib"] * 1024)}


def _commit_all() -> None:
    out_vol.commit()
    model_vol.commit()


@app.function(
    gpu=CFG["gpu"],
    cpu=GPU["cpu"],
    memory=int(GPU["memory_gib"] * 1024),
    timeout=int(GPU["timeout_h"] * 3600),
    volumes={str(OUT): out_vol, str(MODELS): model_vol},
    secrets=[hf_secret],
)
def run_job(spec: dict) -> dict:
    from homog.modal_share import remote

    return remote.run_job(spec, OUT, REPO, _commit_all, admit_next=lambda: admit.spawn("launch"))


@app.function(
    **cpu_kw,
    timeout=3600,
    max_containers=1,  # admissions are serialized: no job is admitted twice
    volumes={str(OUT): out_vol, str(MODELS): model_vol},
    secrets=[hf_secret],
)
def admit(mode: str) -> str:
    from homog.modal_share import remote

    out_vol.reload()
    report = remote.admit(mode, OUT, REPO, spawn=run_job.spawn, commit=_commit_all)
    model_vol.commit()  # the datasets the projection read
    return report


@app.function(**cpu_kw, timeout=1800, volumes={str(OUT): out_vol, str(MODELS): model_vol},
              secrets=[hf_secret])  # fmt: skip
def make_test_spec() -> dict:
    from homog.modal_share import remote

    out_vol.reload()
    spec = remote.test_spec(OUT, REPO, _commit_all)
    model_vol.commit()
    return spec


@app.function(**cpu_kw, timeout=600, secrets=[hf_secret])
def environment() -> dict:
    from homog.modal_share import remote

    return remote.environment(REPO)


@app.function(**cpu_kw, timeout=3600, volumes={str(OUT): out_vol})
def inventory_remote(prefix: str, only: list[str], hashes: str) -> dict:
    from homog.modal_share import remote

    out_vol.reload()
    return remote.inventory(OUT, prefix, only, hashes)


@app.function(**cpu_kw, timeout=3600, volumes={str(OUT): out_vol})
def pack_remote(prefix: str, rels: list[str]) -> bytes:
    from homog.modal_share import remote

    out_vol.reload()
    return remote.pack(OUT, prefix, rels)


# --- local entrypoints (run by the modal CLI's Python) ----------------------------------------


@app.local_entrypoint()
def plan() -> None:
    print(admit.remote("plan"))


@app.local_entrypoint()
def test() -> None:
    env = environment.remote()
    print("environment in the job image:", json.dumps(env, sort_keys=True))
    spec = make_test_spec.remote()
    print(f"test job {spec['job']['id']}: projected ${spec['projected_usd'][0]:.2f}-"
          f"{spec['projected_usd'][1]:.2f}, allowance ${spec['allowance_usd']:.2f}")  # fmt: skip
    rec = run_job.remote(spec)
    print(json.dumps(rec, indent=1, sort_keys=True))


@app.local_entrypoint()
def launch() -> None:
    try:
        env = modal.Function.from_name(CFG["app_name"], "environment").remote()
        if not env.get("llama_ok"):  # the Tulu base stage would fail in its container
            raise SystemExit(f"not launched: {env.get('llama') or env}")
        print(env["llama"])
        deployed = modal.Function.from_name(CFG["app_name"], "admit")
        print(deployed.remote("launch"))
    except modal.exception.NotFoundError as exc:
        raise SystemExit(f"deploy first: `modal deploy modal_app.py` ({exc})") from exc


@app.local_entrypoint()
def check() -> None:
    """The job image's pins and whether the secret's HF_TOKEN reads Llama 3.1 (a CPU container)."""
    print(json.dumps(environment.remote(), indent=1))


@app.local_entrypoint()
def inventory(prefix: str = "", only: str = "", hashes: str = "none", out: str = "-") -> None:
    inv = inventory_remote.remote(prefix, [p for p in only.split(",") if p], hashes)
    text = json.dumps(inv)
    if out == "-":
        print(text)
    else:
        Path(out).write_text(text, encoding="utf-8")


@app.local_entrypoint()
def pack(list_file: str, out: str, prefix: str = "") -> None:
    rels = [r for r in Path(list_file).read_text(encoding="utf-8").splitlines() if r]
    Path(out).write_bytes(pack_remote.remote(prefix, rels))
