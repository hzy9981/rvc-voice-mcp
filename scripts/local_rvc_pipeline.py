#!/usr/bin/env python3
"""
Local RVC v2 Voice Conversion & Praat F0 Speaker Isolation Pipeline.
Runs 100% locally on user hardware (CUDA / MPS / CPU) with zero external API calls.
"""

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import parselmouth
import soundfile as sf
import torch

# Patch PyTorch 2.6+ default weights_only=True for legacy HuBERT / RVC checkpoints
_orig_torch_load = torch.load


def _safe_torch_load(*args, **kwargs):
    kwargs.setdefault("weights_only", False)
    return _orig_torch_load(*args, **kwargs)


torch.load = _safe_torch_load
torch.backends.cudnn.enabled = False


def run_cmd(cmd: list[str]) -> None:
    res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"Command failed: {' '.join(cmd)}\n{res.stderr[-800:]}")


def extract_audio_to_wav(input_path: Path, wav_out: Path, sr: int = 16000) -> None:
    run_cmd([
        "ffmpeg", "-y", "-i", str(input_path),
        "-vn", "-ac", "1", "-ar", str(sr), str(wav_out)
    ])


def isolate_speaker_by_f0(
    wav_path: Path,
    out_wav_path: Path,
    target_gender: str = "all",
    f0_threshold: float = 165.0,
    min_segment_sec: float = 0.25,
) -> Path:
    """
    Isolates male or female speaker segments using Praat fundamental frequency (F0)
    analysis while preserving original timeline silence intervals.
    """
    if target_gender == "all":
        shutil.copy2(wav_path, out_wav_path)
        return out_wav_path

    audio, sr = sf.read(str(wav_path), dtype="float32")
    if audio.ndim > 1:
        audio = np.mean(audio, axis=1)

    snd = parselmouth.Sound(str(wav_path))
    pitch = snd.to_pitch(time_step=0.02, pitch_floor=75.0, pitch_ceiling=500.0)
    f0_values = pitch.selected_array["frequency"]
    times = pitch.xs()

    mask = np.zeros_like(audio, dtype=np.float32)
    hop_samples = int(0.02 * sr)

    for t, f0 in zip(times, f0_values):
        if f0 <= 0:
            continue
        keep = (target_gender == "male" and f0 < f0_threshold) or (
            target_gender == "female" and f0 >= f0_threshold
        )
        if keep:
            center = int(t * sr)
            start = max(0, center - hop_samples)
            end = min(len(audio), center + hop_samples)
            mask[start:end] = 1.0

    # Smooth mask edges to avoid clicks
    kernel_size = max(1, int(0.015 * sr))
    kernel = np.ones(kernel_size, dtype=np.float32) / kernel_size
    smooth_mask = np.convolve(mask, kernel, mode="same")
    isolated = audio * np.clip(smooth_mask, 0.0, 1.0)

    sf.write(str(out_wav_path), isolated, sr)
    return out_wav_path


def split_audio_chunks(wav_path: Path, chunks_dir: Path, chunk_sec: int = 60) -> list[Path]:
    """Splits long audio into fixed-window WAV chunks to prevent VRAM OOM."""
    chunks_dir.mkdir(parents=True, exist_ok=True)
    pattern = chunks_dir / "chunk_%04d.wav"
    run_cmd([
        "ffmpeg", "-y", "-i", str(wav_path),
        "-f", "segment", "-segment_time", str(chunk_sec),
        "-c", "copy", str(pattern)
    ])
    return sorted(chunks_dir.glob("chunk_*.wav"))


def run_rvc_inference_chunks(
    chunks: list[Path],
    out_chunks_dir: Path,
    rvc_repo_dir: Path,
    model_path: Path,
    index_path: Path | None,
    pitch_shift: int,
    index_rate: float,
    f0_method: str = "rmvpe",
) -> list[Path]:
    """Invokes local RVC CLI inference across audio chunks."""
    out_chunks_dir.mkdir(parents=True, exist_ok=True)
    infer_script = rvc_repo_dir / "tools" / "infer_cli.py"
    if not infer_script.exists():
        raise FileNotFoundError(
            f"RVC infer_cli.py not found at {infer_script}. "
            "Set --rvc-dir to your local Retrieval-based-Voice-Conversion-WebUI directory."
        )

    converted_chunks: list[Path] = []
    env = os.environ.copy()
    env["PYTHONPATH"] = str(rvc_repo_dir) + os.pathsep + env.get("PYTHONPATH", "")

    for idx, chunk in enumerate(chunks):
        out_chunk = out_chunks_dir / f"conv_{idx:04d}.wav"
        cmd = [
            sys.executable,
            str(infer_script),
            "--f0up_key", str(pitch_shift),
            "--input_path", str(chunk),
            "--index_path", str(index_path) if index_path else "",
            "--f0method", f0_method,
            "--opt_path", str(out_chunk),
            "--model_name", str(model_path),
            "--index_rate", str(index_rate),
            "--device", "cuda:0" if torch.cuda.is_available() else "cpu",
            "--is_half", "True" if torch.cuda.is_available() else "False",
        ]
        res = subprocess.run(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        if res.returncode != 0:
            raise RuntimeError(f"RVC inference failed on {chunk.name}:\n{res.stderr[-800:]}")
        converted_chunks.append(out_chunk)

    return converted_chunks


def concat_wav_chunks(chunks: list[Path], output_wav: Path) -> None:
    if len(chunks) == 1:
        shutil.copy2(chunks[0], output_wav)
        return
    list_file = output_wav.parent / "concat_list.txt"
    list_file.write_text(
        "\n".join(f"file '{c.resolve().as_posix()}'" for c in chunks),
        encoding="utf-8",
    )
    run_cmd([
        "ffmpeg", "-y", "-f", "concat", "-safe", "0",
        "-i", str(list_file), "-c", "copy", str(output_wav)
    ])


def mux_audio_with_video(video_in: Path, audio_in: Path, video_out: Path) -> None:
    run_cmd([
        "ffmpeg", "-y",
        "-i", str(video_in),
        "-i", str(audio_in),
        "-c:v", "copy",
        "-map", "0:v:0",
        "-map", "1:a:0",
        "-shortest",
        str(video_out),
    ])


def main() -> None:
    parser = argparse.ArgumentParser(description="Local RVC Voice Conversion & Speaker Isolation")
    parser.add_argument("--input", required=True, help="Input audio (.wav/.mp3/.m4a) or video (.mp4)")
    parser.add_argument("--output", required=True, help="Output file path (.wav or .mp4)")
    parser.add_argument("--model", required=True, help="Path to local RVC .pth model checkpoint")
    parser.add_argument("--index", default="", help="Optional path to local FAISS .index file")
    parser.add_argument("--rvc-dir", default=os.getenv("RVC_ROOT", "./Retrieval-based-Voice-Conversion-WebUI"), help="Local RVC codebase path")
    parser.add_argument("--isolate", choices=["all", "male", "female"], default="all", help="Praat F0 speaker filter")
    parser.add_argument("--f0-threshold", type=float, default=165.0, help="Male/Female F0 split threshold in Hz")
    parser.add_argument("--pitch", type=int, default=0, help="Pitch shift in semitones")
    parser.add_argument("--index-rate", type=float, default=0.75, help="Feature retrieval ratio (0.0-1.0)")
    parser.add_argument("--chunk-sec", type=int, default=60, help="Audio chunk duration in seconds")
    args = parser.parse_args()

    input_path = Path(args.input).resolve()
    output_path = Path(args.output).resolve()
    model_path = Path(args.model).resolve()
    index_path = Path(args.index).resolve() if args.index else None
    rvc_dir = Path(args.rvc_dir).resolve()

    if not input_path.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")
    if not model_path.exists():
        raise FileNotFoundError(f"RVC model (.pth) not found: {model_path}")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    is_video = input_path.suffix.lower() in {".mp4", ".mov", ".mkv", ".webm"}

    with tempfile.TemporaryDirectory(prefix="rvc_local_") as tmp:
        tmp_dir = Path(tmp)
        raw_wav = tmp_dir / "extracted.wav"
        isolated_wav = tmp_dir / "isolated.wav"
        merged_wav = tmp_dir / "converted.wav"

        print("[1/4] Extracting mono WAV track...")
        extract_audio_to_wav(input_path, raw_wav, sr=40000)

        print(f"[2/4] Running Praat F0 speaker isolation (mode={args.isolate})...")
        isolate_speaker_by_f0(raw_wav, isolated_wav, target_gender=args.isolate, f0_threshold=args.f0_threshold)

        print("[3/4] Chunking audio and running local RVC v2 inference...")
        chunks = split_audio_chunks(isolated_wav, tmp_dir / "in_chunks", chunk_sec=args.chunk_sec)
        conv_chunks = run_rvc_inference_chunks(
            chunks=chunks,
            out_chunks_dir=tmp_dir / "out_chunks",
            rvc_repo_dir=rvc_dir,
            model_path=model_path,
            index_path=index_path,
            pitch_shift=args.pitch,
            index_rate=args.index_rate,
        )
        concat_wav_chunks(conv_chunks, merged_wav)

        print("[4/4] Writing final output...")
        if is_video and output_path.suffix.lower() in {".mp4", ".mov", ".mkv"}:
            mux_audio_with_video(input_path, merged_wav, output_path)
        else:
            shutil.copy2(merged_wav, output_path)

    print(f"Done! Output saved to: {output_path}")


if __name__ == "__main__":
    main()
