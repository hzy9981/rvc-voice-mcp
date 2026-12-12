import os
import sys
import uuid
import json
import shutil
import subprocess
import threading
from pathlib import Path
from typing import Optional, Dict, Any

import uvicorn
from mcp.server.fastmcp import Context, FastMCP

try:
    from rvc_mcp.auth_middleware import RVCQuotaAuthMiddleware, get_default_policy
except ImportError:
    from .auth_middleware import RVCQuotaAuthMiddleware, get_default_policy

WORKSPACE_DIR = Path(os.getenv("WORKSPACE_DIR", "/workspace"))
RVC_ROOT = Path(os.getenv("RVC_ROOT", "/opt/RVC"))
MODELS_DIR = WORKSPACE_DIR / "models"
DATASETS_DIR = WORKSPACE_DIR / "datasets"
OUTPUTS_DIR = WORKSPACE_DIR / "outputs"
SCRIPTS_DIR = Path(__file__).resolve().parents[2] / "scripts"

for d in (MODELS_DIR, DATASETS_DIR, OUTPUTS_DIR):
    d.mkdir(parents=True, exist_ok=True)

HOST = os.getenv("HOST", "0.0.0.0")
PORT = int(os.getenv("PORT", "8080"))

mcp = FastMCP("rvc-voice-mcp", host=HOST, port=PORT)

TASKS: Dict[str, Dict[str, Any]] = {}
TASKS_LOCK = threading.Lock()


def _get_current_policy(ctx: Optional[Context] = None) -> Dict[str, Any]:
    if ctx is not None:
        req = getattr(getattr(ctx, "request_context", None), "request", None)
        if req is not None:
            state = getattr(req, "state", None)
            policy = getattr(state, "rvc_policy", None)
            if isinstance(policy, dict):
                return policy
    return get_default_policy()


def _probe_media_duration_seconds(media_path: str) -> Optional[float]:
    try:
        proc = subprocess.run(
            [
                "ffprobe",
                "-v",
                "error",
                "-show_entries",
                "format=duration",
                "-of",
                "default=noprint_wrappers=1:nokey=1",
                media_path,
            ],
            capture_output=True,
            text=True,
            timeout=15,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            return float(proc.stdout.strip())
    except Exception:
        return None
    return None


def _run_cmd(cmd: list[str], cwd: Optional[Path] = None, env: Optional[dict] = None) -> tuple[int, str]:
    merged_env = os.environ.copy()
    if env:
        merged_env.update(env)
    proc = subprocess.run(
        cmd,
        cwd=str(cwd) if cwd else None,
        env=merged_env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    return proc.returncode, proc.stdout


@mcp.tool()
def rvc_list_models() -> Dict[str, Any]:
    """List available trained RVC models (.pth) and corresponding index files in the workspace."""
    models = []
    if MODELS_DIR.exists():
        for p in sorted(MODELS_DIR.rglob("*.pth")):
            rel = p.relative_to(MODELS_DIR)
            idx = p.with_suffix(".index")
            if not idx.exists():
                candidates = list(p.parent.glob("*.index"))
                idx = candidates[0] if candidates else None
            models.append({
                "name": p.stem,
                "pth_path": str(p),
                "index_path": str(idx) if idx and idx.exists() else None,
                "relative_path": str(rel),
                "size_mb": round(p.stat().st_size / (1024 * 1024), 2),
            })
    return {"workspace_models_dir": str(MODELS_DIR), "models": models}


@mcp.tool()
def rvc_prepare_dataset(
    model_name: str,
    input_audio_path: str,
    sample_rate: int = 48000,
) -> Dict[str, Any]:
    """Slice and resample raw vocal audio into an RVC training dataset directory."""
    src = Path(input_audio_path)
    if not src.exists():
        return {"ok": False, "error": f"Input audio not found: {input_audio_path}"}

    ds_dir = DATASETS_DIR / model_name
    sliced_dir = ds_dir / "0_gt_wavs"
    sliced_dir.mkdir(parents=True, exist_ok=True)

    if src.is_dir():
        audio_files = [p for p in src.iterdir() if p.suffix.lower() in {".wav", ".mp3", ".flac", ".m4a", ".ogg"}]
    else:
        audio_files = [src]

    if not audio_files:
        return {"ok": False, "error": "No valid audio files found."}

    slice_script = SCRIPTS_DIR / "slice_audio.py"
    logs = []
    for f in audio_files:
        rc, out = _run_cmd([
            sys.executable,
            str(slice_script),
            str(f),
            str(sliced_dir),
            "--sample_rate",
            str(sample_rate),
        ])
        logs.append(f"[{f.name}] rc={rc}\n{out[-500:]}")
        if rc != 0:
            return {"ok": False, "error": "Slicing failed", "logs": "\n".join(logs)}

    wavs = list(sliced_dir.glob("*.wav"))
    return {
        "ok": True,
        "model_name": model_name,
        "dataset_dir": str(sliced_dir),
        "num_segments": len(wavs),
        "sample_rate": sample_rate,
    }


@mcp.tool()
def rvc_extract_speaker_by_f0(
    input_audio_path: str,
    output_dir: Optional[str] = None,
    min_segment_sec: float = 0.8,
    ctx: Optional[Context] = None,
) -> Dict[str, Any]:
    """Separate multi-speaker audio by pitch (F0) clustering when multiple people speak in one file."""
    policy = _get_current_policy(ctx)
    if not policy.get("allow_multi_speaker", False):
        return {
            "ok": False,
            "error": "quota_exceeded",
            "tier": policy.get("tier", "free"),
            "message": "Multi-speaker F0 isolation is disabled for the free tier. Upgrade to Pro or Enterprise.",
        }

    src = Path(input_audio_path)
    if not src.exists():
        return {"ok": False, "error": f"Input audio not found: {input_audio_path}"}

    out_dir = Path(output_dir) if output_dir else (OUTPUTS_DIR / f"f0_split_{uuid.uuid4().hex[:8]}")
    out_dir.mkdir(parents=True, exist_ok=True)
    script = SCRIPTS_DIR / "f0_speaker_split.py"

    rc, out = _run_cmd([
        sys.executable,
        str(script),
        str(src),
        str(out_dir),
        "--min_sec",
        str(min_segment_sec),
    ])
    if rc != 0:
        return {"ok": False, "error": "F0 speaker split failed", "output": out[-1000:]}

    clusters = {}
    for sub in sorted(out_dir.iterdir()):
        if sub.is_dir():
            files = sorted([str(p) for p in sub.glob("*.wav")])
            if files:
                clusters[sub.name] = files

    return {
        "ok": True,
        "output_dir": str(out_dir),
        "clusters": clusters,
        "raw_log": out[-800:],
    }


@mcp.tool()
def rvc_train_model(
    model_name: str,
    dataset_dir: Optional[str] = None,
    epochs: int = 100,
    batch_size: int = 8,
    sample_rate: str = "48k",
    ctx: Optional[Context] = None,
) -> Dict[str, Any]:
    """Start an asynchronous RVC voice model training job (preprocess, feature extract, train, index)."""
    policy = _get_current_policy(ctx)
    max_epochs = policy.get("max_epochs")
    if max_epochs is not None and epochs > int(max_epochs):
        return {
            "ok": False,
            "error": "quota_exceeded",
            "tier": policy.get("tier", "free"),
            "max_epochs": int(max_epochs),
            "requested_epochs": epochs,
            "message": f"Requested epochs ({epochs}) exceeds the {max_epochs}-epoch limit for tier '{policy.get('tier', 'free')}'.",
        }

    ds_path = Path(dataset_dir) if dataset_dir else (DATASETS_DIR / model_name / "0_gt_wavs")
    if not ds_path.exists():
        return {"ok": False, "error": f"Dataset directory not found: {ds_path}"}

    task_id = uuid.uuid4().hex[:12]
    model_out_dir = MODELS_DIR / model_name
    model_out_dir.mkdir(parents=True, exist_ok=True)

    with TASKS_LOCK:
        TASKS[task_id] = {
            "task_id": task_id,
            "type": "train",
            "model_name": model_name,
            "status": "queued",
            "log": "",
        }

    def _worker():
        with TASKS_LOCK:
            TASKS[task_id]["status"] = "running"
        train_script = SCRIPTS_DIR / "train_pipeline.py"
        rc, out = _run_cmd([
            sys.executable,
            str(train_script),
            "--model_name", model_name,
            "--dataset_dir", str(ds_path),
            "--rvc_root", str(RVC_ROOT),
            "--models_dir", str(MODELS_DIR),
            "--epochs", str(epochs),
            "--batch_size", str(batch_size),
            "--sample_rate", sample_rate,
        ])
        with TASKS_LOCK:
            TASKS[task_id]["status"] = "completed" if rc == 0 else "failed"
            TASKS[task_id]["returncode"] = rc
            TASKS[task_id]["log"] = out[-4000:]

    threading.Thread(target=_worker, daemon=True).start()
    return {
        "ok": True,
        "task_id": task_id,
        "status": "queued",
        "message": f"Training started for model '{model_name}'. Poll rvc_get_task_status('{task_id}') for progress.",
    }


@mcp.tool()
def rvc_convert_media(
    input_media_path: str,
    model_name: str,
    output_path: Optional[str] = None,
    f0_up_key: int = 0,
    f0_method: str = "rmvpe",
    index_rate: float = 0.75,
    chunk_seconds: int = 60,
    ctx: Optional[Context] = None,
) -> Dict[str, Any]:
    """Convert voice in an audio or video file (e.g., .wav, .mp3, .mp4) using a trained RVC model. Preserves video stream if input is video."""
    policy = _get_current_policy(ctx)
    max_seconds = policy.get("max_convert_seconds")
    if max_seconds is not None:
        max_sec_int = int(max_seconds)
        duration = _probe_media_duration_seconds(input_media_path)
        if duration is not None and duration > float(max_sec_int):
            return {
                "ok": False,
                "error": "quota_exceeded",
                "tier": policy.get("tier", "free"),
                "max_convert_seconds": max_sec_int,
                "duration_seconds": round(duration, 2),
                "message": f"Input media duration ({duration:.1f}s) exceeds the {max_sec_int}s single-conversion limit for tier '{policy.get('tier', 'free')}'.",
            }
        if duration is None and chunk_seconds > max_sec_int:
            return {
                "ok": False,
                "error": "quota_exceeded",
                "tier": policy.get("tier", "free"),
                "max_convert_seconds": max_sec_int,
                "message": f"chunk_seconds ({chunk_seconds}s) exceeds the {max_sec_int}s limit for tier '{policy.get('tier', 'free')}'.",
            }

    src = Path(input_media_path)
    if not src.exists():
        return {"ok": False, "error": f"Input media not found: {input_media_path}"}

    pth_candidates = list((MODELS_DIR / model_name).glob("*.pth"))
    if not pth_candidates:
        pth_candidates = [p for p in MODELS_DIR.rglob("*.pth") if p.stem == model_name]
    if not pth_candidates:
        return {"ok": False, "error": f"Model '{model_name}' .pth not found under {MODELS_DIR}"}

    pth_path = pth_candidates[0]
    idx_candidates = list(pth_path.parent.glob("*.index"))
    idx_path = str(idx_candidates[0]) if idx_candidates else ""

    out_file = Path(output_path) if output_path else (OUTPUTS_DIR / f"{src.stem}_rvc_{model_name}{src.suffix}")
    out_file.parent.mkdir(parents=True, exist_ok=True)

    infer_script = SCRIPTS_DIR / "infer_media.py"
    cmd = [
        sys.executable,
        str(infer_script),
        "--input", str(src),
        "--output", str(out_file),
        "--pth", str(pth_path),
        "--f0_up_key", str(f0_up_key),
        "--f0_method", f0_method,
        "--index_rate", str(index_rate),
        "--chunk_seconds", str(chunk_seconds),
        "--rvc_root", str(RVC_ROOT),
    ]
    if idx_path:
        cmd.extend(["--index", idx_path])

    rc, out = _run_cmd(cmd)
    if rc != 0:
        return {"ok": False, "error": "Conversion failed", "log": out[-2000:]}

    return {
        "ok": True,
        "output_path": str(out_file),
        "model_used": str(pth_path),
        "log": out[-1000:],
    }


@mcp.tool()
def rvc_get_task_status(task_id: str) -> Dict[str, Any]:
    """Query status and logs of an asynchronous RVC training task."""
    with TASKS_LOCK:
        task = TASKS.get(task_id)
        if not task:
            return {"ok": False, "error": f"Unknown task_id: {task_id}"}
        return {"ok": True, **task}


if __name__ == "__main__":
    transport = os.getenv("MCP_TRANSPORT", "streamable-http")
    if transport == "stdio" or "--stdio" in sys.argv:
        mcp.run(transport="stdio")
    else:
        app = mcp.streamable_http_app()
        app.add_middleware(RVCQuotaAuthMiddleware)
        uvicorn.run(app, host=HOST, port=PORT)
