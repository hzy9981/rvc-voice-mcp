import os
import sys
import uuid
import json
import shutil
import subprocess
import threading
from pathlib import Path
from typing import Optional, Dict, Any

from mcp.server.fastmcp import FastMCP

WORKSPACE_DIR = Path(os.getenv("WORKSPACE_DIR", "/workspace"))
RVC_ROOT = Path(os.getenv("RVC_ROOT", "/opt/RVC"))
MODELS_DIR = WORKSPACE_DIR / "models"
DATASETS_DIR = WORKSPACE_DIR / "datasets"
OUTPUTS_DIR = WORKSPACE_DIR / "outputs"
SCRIPTS_DIR = Path(__file__).resolve().parents[2] / "scripts"

for d in (WORKSPACE_DIR, MODELS_DIR, DATASETS_DIR, OUTPUTS_DIR):
    d.mkdir(parents=True, exist_ok=True)

HOST = os.getenv("HOST", "0.0.0.0")
PORT = int(os.getenv("PORT", "8080"))

mcp = FastMCP("rvc-voice-mcp", host=HOST, port=PORT)

TASKS: Dict[str, Dict[str, Any]] = {}
TASKS_LOCK = threading.Lock()


def _update_task(task_id: str, **kwargs: Any) -> None:
    with TASKS_LOCK:
        if task_id not in TASKS:
            TASKS[task_id] = {}
        TASKS[task_id].update(kwargs)


def _run_subprocess_task(task_id: str, cmd: list[str], extra_meta: Optional[Dict[str, Any]] = None) -> None:
    _update_task(task_id, status="running", command=" ".join(cmd))
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            env={**os.environ, "TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD": "1"},
        )
        if proc.returncode == 0:
            _update_task(
                task_id,
                status="completed",
                stdout=proc.stdout[-4000:],
                stderr=proc.stderr[-2000:],
                **(extra_meta or {}),
            )
        else:
            _update_task(
                task_id,
                status="failed",
                returncode=proc.returncode,
                stdout=proc.stdout[-4000:],
                stderr=proc.stderr[-4000:],
            )
    except Exception as exc:
        _update_task(task_id, status="failed", error=str(exc))


@mcp.tool()
def rvc_list_models() -> Dict[str, Any]:
    """List available trained RVC voice models (.pth) and FAISS index files in the workspace."""
    models = []
    if MODELS_DIR.exists():
        for model_dir in sorted(MODELS_DIR.iterdir()):
            if model_dir.is_dir():
                pths = [str(p) for p in model_dir.glob("*.pth")]
                indexes = [str(p) for p in model_dir.glob("*.index")]
                if pths or indexes:
                    models.append({"name": model_dir.name, "weights": pths, "indexes": indexes})
        for pth in sorted(MODELS_DIR.glob("*.pth")):
            models.append({"name": pth.stem, "weights": [str(pth)], "indexes": []})
    return {"workspace": str(WORKSPACE_DIR), "models": models}


@mcp.tool()
def rvc_prepare_dataset(
    model_name: str,
    input_audio_path: str,
    sample_rate: int = 48000,
) -> Dict[str, Any]:
    """Prepare and normalize audio files into a clean dataset directory for RVC training."""
    src = Path(input_audio_path)
    if not src.exists():
        return {"status": "error", "message": f"Input path not found: {input_audio_path}"}

    dataset_dir = DATASETS_DIR / model_name
    dataset_dir.mkdir(parents=True, exist_ok=True)

    files = [src] if src.is_file() else sorted(
        [p for p in src.rglob("*") if p.suffix.lower() in {".wav", ".mp3", ".flac", ".m4a", ".ogg"}]
    )
    converted = []
    for idx, f in enumerate(files):
        out_wav = dataset_dir / f"seg_{idx:04d}.wav"
        cmd = [
            "ffmpeg", "-y", "-i", str(f),
            "-ac", "1", "-ar", str(sample_rate),
            "-vn", str(out_wav),
        ]
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode == 0:
            converted.append(str(out_wav))

    return {
        "status": "ok",
        "model_name": model_name,
        "dataset_dir": str(dataset_dir),
        "num_files": len(converted),
        "files": converted[:20],
    }


@mcp.tool()
def rvc_extract_speaker_by_f0(
    input_audio_path: str,
    output_dir: Optional[str] = None,
    min_segment_sec: float = 0.8,
) -> Dict[str, Any]:
    """Isolate target speaker segments from a multi-speaker recording using Praat parselmouth F0 bimodal clustering."""
    import numpy as np
    import parselmouth
    import soundfile as sf

    src = Path(input_audio_path)
    if not src.exists():
        return {"status": "error", "message": f"Input audio not found: {input_audio_path}"}

    out_root = Path(output_dir) if output_dir else (OUTPUTS_DIR / f"f0_split_{uuid.uuid4().hex[:8]}")
    low_dir = out_root / "speaker_low_f0"
    high_dir = out_root / "speaker_high_f0"
    low_dir.mkdir(parents=True, exist_ok=True)
    high_dir.mkdir(parents=True, exist_ok=True)

    snd = parselmouth.Sound(str(src))
    sr = int(snd.sampling_frequency)
    samples = snd.values[0]
    pitch = snd.to_pitch(time_step=0.01, pitch_floor=60.0, pitch_ceiling=500.0)
    f0_vals = pitch.selected_array["frequency"]
    times = pitch.xs()

    voiced = f0_vals[f0_vals > 0]
    if len(voiced) < 10:
        return {"status": "error", "message": "Insufficient voiced frames for F0 bimodal clustering."}

    # 2-means clustering on log-F0
    log_f0 = np.log(voiced)
    c1, c2 = np.percentile(log_f0, 25), np.percentile(log_f0, 75)
    for _ in range(15):
        d1 = np.abs(log_f0 - c1)
        d2 = np.abs(log_f0 - c2)
        m1 = d1 <= d2
        if np.any(m1):
            c1 = float(np.mean(log_f0[m1]))
        if np.any(~m1):
            c2 = float(np.mean(log_f0[~m1]))
    threshold_hz = float(np.exp(0.5 * (c1 + c2)))

    # Segment into contiguous voiced chunks
    segments = []
    in_seg = False
    start_t = 0.0
    seg_f0s = []
    for t, f0 in zip(times, f0_vals):
        if f0 > 0:
            if not in_seg:
                in_seg = True
                start_t = float(t)
                seg_f0s = [float(f0)]
            else:
                seg_f0s.append(float(f0))
        else:
            if in_seg:
                end_t = float(t)
                if end_t - start_t >= min_segment_sec:
                    segments.append((start_t, end_t, float(np.median(seg_f0s))))
                in_seg = False

    low_count, high_count = 0, 0
    for idx, (st, et, med_f0) in enumerate(segments):
        s_idx, e_idx = max(0, int(st * sr)), min(len(samples), int(et * sr))
        clip = samples[s_idx:e_idx]
        if med_f0 <= threshold_hz:
            sf.write(str(low_dir / f"low_{idx:04d}.wav"), clip, sr)
            low_count += 1
        else:
            sf.write(str(high_dir / f"high_{idx:04d}.wav"), clip, sr)
            high_count += 1

    return {
        "status": "ok",
        "threshold_hz": round(threshold_hz, 2),
        "low_f0_dir": str(low_dir),
        "low_f0_segments": low_count,
        "high_f0_dir": str(high_dir),
        "high_f0_segments": high_count,
    }


@mcp.tool()
def rvc_train_model(
    model_name: str,
    dataset_dir: Optional[str] = None,
    epochs: int = 100,
    batch_size: int = 8,
    sample_rate: str = "48k",
) -> Dict[str, Any]:
    """Start an asynchronous RVC voice model training job in a background thread and return a task_id."""
    ds_path = Path(dataset_dir) if dataset_dir else (DATASETS_DIR / model_name)
    if not ds_path.exists():
        return {"status": "error", "message": f"Dataset directory not found: {ds_path}"}

    task_id = f"train_{uuid.uuid4().hex[:10]}"
    model_out = MODELS_DIR / model_name
    model_out.mkdir(parents=True, exist_ok=True)

    cmd = [
        sys.executable,
        str(SCRIPTS_DIR / "run_train_pipeline.py"),
        "--model-name", model_name,
        "--dataset-dir", str(ds_path),
        "--output-dir", str(model_out),
        "--epochs", str(epochs),
        "--batch-size", str(batch_size),
        "--sample-rate", sample_rate,
    ]
    _update_task(task_id, status="queued", type="train", model_name=model_name, output_dir=str(model_out))
    t = threading.Thread(
        target=_run_subprocess_task,
        args=(task_id, cmd, {"output_dir": str(model_out)}),
        daemon=True,
    )
    t.start()
    return {"status": "accepted", "task_id": task_id, "model_name": model_name}


@mcp.tool()
def rvc_convert_media(
    input_media_path: str,
    model_name: str,
    output_path: Optional[str] = None,
    f0_up_key: int = 0,
    f0_method: str = "rmvpe",
    index_rate: float = 0.75,
    chunk_seconds: int = 60,
) -> Dict[str, Any]:
    """Start an asynchronous pause-aware 60s chunked RVC inference and MP4 remuxing job, returning a task_id."""
    src = Path(input_media_path)
    if not src.exists():
        return {"status": "error", "message": f"Input media not found: {input_media_path}"}

    model_dir = MODELS_DIR / model_name
    pths = sorted(model_dir.glob("*.pth")) if model_dir.exists() else []
    if not pths:
        direct_pth = MODELS_DIR / f"{model_name}.pth"
        if direct_pth.exists():
            pths = [direct_pth]
    if not pths:
        return {"status": "error", "message": f"No .pth model found for '{model_name}' in {MODELS_DIR}"}

    indexes = sorted(model_dir.glob("*.index")) if model_dir.exists() else []
    out_file = Path(output_path) if output_path else (OUTPUTS_DIR / f"{src.stem}_{model_name}{src.suffix}")
    out_file.parent.mkdir(parents=True, exist_ok=True)

    task_id = f"infer_{uuid.uuid4().hex[:10]}"
    cmd = [
        sys.executable,
        str(SCRIPTS_DIR / "run_infer_pipeline.py"),
        "--input", str(src),
        "--output", str(out_file),
        "--model-path", str(pths[0]),
        "--f0-up-key", str(f0_up_key),
        "--f0-method", f0_method,
        "--index-rate", str(index_rate),
        "--chunk-seconds", str(chunk_seconds),
    ]
    if indexes:
        cmd.extend(["--index-path", str(indexes[0])])

    _update_task(task_id, status="queued", type="convert", model_name=model_name, output_path=str(out_file))
    t = threading.Thread(
        target=_run_subprocess_task,
        args=(task_id, cmd, {"output_path": str(out_file)}),
        daemon=True,
    )
    t.start()
    return {"status": "accepted", "task_id": task_id, "output_path": str(out_file)}


@mcp.tool()
def rvc_get_task_status(task_id: str) -> Dict[str, Any]:
    """Query the current status and logs of an asynchronous training or media conversion task."""
    with TASKS_LOCK:
        if task_id not in TASKS:
            return {"status": "not_found", "task_id": task_id}
        return {"task_id": task_id, **TASKS[task_id]}


if __name__ == "__main__":
    transport = os.getenv("MCP_TRANSPORT", "streamable-http")
    if transport == "stdio" or "--stdio" in sys.argv:
        mcp.run(transport="stdio")
    else:
        mcp.run(transport="streamable-http")
