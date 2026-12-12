import os
import sys
import json
import tempfile
import argparse
import subprocess
from pathlib import Path

# Compatibility patches for PyTorch 2.3+ / RVC
os.environ["TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"] = "1"
sys.modules["tensorflow"] = None

import torch
import numpy as np
import soundfile as sf

torch.backends.cudnn.enabled = False

_orig_torch_load = torch.load


def _patched_torch_load(*args, **kwargs):
    kwargs.setdefault("weights_only", False)
    return _orig_torch_load(*args, **kwargs)


torch.load = _patched_torch_load


def split_audio_pause_aware(audio: np.ndarray, sr: int, target_chunk_sec: int = 60) -> list[tuple[int, int]]:
    """Split audio into ~60s chunks at low-energy pause boundaries to avoid mid-word cuts."""
    total_samples = len(audio)
    target_samples = target_chunk_sec * sr
    if total_samples <= target_samples:
        return [(0, total_samples)]

    win = int(0.05 * sr)  # 50ms RMS window
    chunks = []
    start = 0
    while start < total_samples:
        ideal_end = min(total_samples, start + target_samples)
        if ideal_end == total_samples:
            chunks.append((start, total_samples))
            break

        search_lo = max(start + int(0.5 * target_samples), ideal_end - 5 * sr)
        search_hi = min(total_samples, ideal_end + 5 * sr)
        best_pos = ideal_end
        min_rms = float("inf")
        for pos in range(search_lo, search_hi - win, win):
            rms = float(np.sqrt(np.mean(audio[pos : pos + win] ** 2)))
            if rms < min_rms:
                min_rms = rms
                best_pos = pos + win // 2
        chunks.append((start, best_pos))
        start = best_pos
    return chunks


def main():
    parser = argparse.ArgumentParser(description="RVC 60s Pause-Aware Chunked Inference + MP4 Remux")
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--index-path", default="")
    parser.add_argument("--f0-up-key", type=int, default=0)
    parser.add_argument("--f0-method", default="rmvpe")
    parser.add_argument("--index-rate", type=float, default=0.75)
    parser.add_argument("--chunk-seconds", type=int, default=60)
    parser.add_argument("--rvc-root", default=os.getenv("RVC_ROOT", "/opt/RVC"))
    args = parser.parse_args()

    rvc_root = Path(args.rvc_root)
    sys.path.insert(0, str(rvc_root))
    os.environ["weight_root"] = str(Path(args.model_path).parent)
    os.environ["index_root"] = str(Path(args.index_path).parent) if args.index_path else ""

    from configs.config import Config
    from infer.modules.vc.modules import VC

    inp = Path(args.input)
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    is_video = inp.suffix.lower() in {".mp4", ".mov", ".mkv", ".avi", ".webm"}

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        raw_wav = tmp / "input_audio.wav"
        subprocess.run(
            ["ffmpeg", "-y", "-i", str(inp), "-ac", "1", "-ar", "48000", "-vn", str(raw_wav)],
            check=True,
            capture_output=True,
        )

        audio, sr = sf.read(str(raw_wav), dtype="float32")
        if audio.ndim > 1:
            audio = np.mean(audio, axis=1)

        cfg = Config()
        vc = VC(cfg)
        vc.get_vc(Path(args.model_path).name)

        chunks = split_audio_pause_aware(audio, sr, args.chunk_seconds)
        converted_parts = []
        out_sr = sr

        for idx, (s, e) in enumerate(chunks):
            chunk_wav = tmp / f"chunk_{idx:04d}.wav"
            sf.write(str(chunk_wav), audio[s:e], sr)
            info, (tgt_sr, audio_opt) = vc.vc_single(
                0,
                str(chunk_wav),
                args.f0_up_key,
                None,
                args.f0_method,
                args.index_path,
                args.index_path,
                args.index_rate,
                3,
                0,
                0.25,
                0.33,
            )
            out_sr = tgt_sr
            converted_parts.append(audio_opt)

        full_audio = np.concatenate(converted_parts, axis=0)
        converted_wav = tmp / "converted.wav"
        sf.write(str(converted_wav), full_audio, out_sr)

        if is_video:
            subprocess.run(
                [
                    "ffmpeg", "-y",
                    "-i", str(inp),
                    "-i", str(converted_wav),
                    "-c:v", "copy",
                    "-map", "0:v:0",
                    "-map", "1:a:0",
                    "-shortest",
                    str(out),
                ],
                check=True,
                capture_output=True,
            )
        else:
            subprocess.run(
                ["ffmpeg", "-y", "-i", str(converted_wav), str(out)],
                check=True,
                capture_output=True,
            )

    print(json.dumps({"status": "completed", "output": str(out), "chunks": len(chunks)}))


if __name__ == "__main__":
    main()
