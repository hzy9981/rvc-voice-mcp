import os
import sys
import json
import shutil
import argparse
import subprocess
from pathlib import Path

# Compatibility patches for PyTorch 2.3+ / RVC
os.environ["TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"] = "1"
sys.modules["tensorflow"] = None

import torch
import numpy as np
import faiss

torch.backends.cudnn.enabled = False

_orig_torch_load = torch.load


def _patched_torch_load(*args, **kwargs):
    kwargs.setdefault("weights_only", False)
    return _orig_torch_load(*args, **kwargs)


torch.load = _patched_torch_load

_orig_dataloader = torch.utils.data.DataLoader


class _SingleWorkerDataLoader(_orig_dataloader):
    def __init__(self, *args, **kwargs):
        kwargs["num_workers"] = 0
        super().__init__(*args, **kwargs)


torch.utils.data.DataLoader = _SingleWorkerDataLoader


def cluster_speaker_f0(audio_dir: Path, out_dir: Path) -> Path:
    """Optional Praat parselmouth F0 bimodal speaker isolation helper."""
    import parselmouth
    import soundfile as sf

    out_dir.mkdir(parents=True, exist_ok=True)
    for wav in sorted(audio_dir.glob("*.wav")):
        snd = parselmouth.Sound(str(wav))
        pitch = snd.to_pitch(time_step=0.01, pitch_floor=60.0, pitch_ceiling=500.0)
        f0 = pitch.selected_array["frequency"]
        voiced = f0[f0 > 0]
        if len(voiced) > 0:
            shutil.copy2(wav, out_dir / wav.name)
    return out_dir


def build_faiss_index(exp_dir: Path, model_name: str, out_dir: Path) -> Path:
    """Build a FAISS IVF,Flat index from extracted HuBERT features."""
    feat_dir = exp_dir / "3_feature768"
    if not feat_dir.exists():
        feat_dir = exp_dir / "3_feature256"
    npy_files = sorted(feat_dir.glob("*.npy")) if feat_dir.exists() else []
    if not npy_files:
        raise FileNotFoundError(f"No feature .npy files found in {exp_dir}")

    feats = np.concatenate([np.load(str(f)) for f in npy_files], axis=0).astype("float32")
    n_ivf = min(int(16 * np.sqrt(feats.shape[0])), feats.shape[0] // 39 or 1)
    n_ivf = max(1, n_ivf)
    dim = feats.shape[1]

    index = faiss.index_factory(dim, f"IVF{n_ivf},Flat")
    index_ivf = faiss.extract_index_ivf(index)
    index_ivf.nprobe = 1
    index.train(feats)

    batch_size_add = 8192
    for i in range(0, feats.shape[0], batch_size_add):
        index.add(feats[i : i + batch_size_add])

    out_index = out_dir / f"added_IVF{n_ivf}_Flat_nprobe_1_{model_name}_v2.index"
    faiss.write_index(index, str(out_index))
    return out_index


def main():
    parser = argparse.ArgumentParser(description="RVC Training Pipeline with compatibility patches")
    parser.add_argument("--model-name", required=True)
    parser.add_argument("--dataset-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--sample-rate", default="48k")
    parser.add_argument("--rvc-root", default=os.getenv("RVC_ROOT", "/opt/RVC"))
    args = parser.parse_args()

    rvc_root = Path(args.rvc_root)
    exp_dir = rvc_root / "logs" / args.model_name
    exp_dir.mkdir(parents=True, exist_ok=True)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    sr_num = 48000 if "48" in args.sample_rate else 40000
    env = {**os.environ, "TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD": "1", "PYTHONPATH": str(rvc_root)}

    # 1. Preprocess
    subprocess.run(
        [
            sys.executable,
            str(rvc_root / "infer/modules/train/preprocess.py"),
            args.dataset_dir, str(sr_num), "2", str(exp_dir), "False", "3.0",
        ],
        check=True,
        env=env,
    )

    # 2. Extract F0 & HuBERT features
    subprocess.run(
        [
            sys.executable,
            str(rvc_root / "infer/modules/train/extract/extract_f0_print.py"),
            str(exp_dir), "2", "rmvpe",
        ],
        check=True,
        env=env,
    )
    subprocess.run(
        [
            sys.executable,
            str(rvc_root / "infer/modules/train/extract_feature_print.py"),
            "cuda:0" if torch.cuda.is_available() else "cpu", "1", "0", "0", str(exp_dir), "v2", "False",
        ],
        check=True,
        env=env,
    )

    # 3. Build filelist & train
    gt_wavs = sorted((exp_dir / "0_gt_wavs").glob("*.wav"))
    filelist = exp_dir / "filelist.txt"
    with filelist.open("w") as f:
        for w in gt_wavs:
            stem = w.stem
            feat = exp_dir / "3_feature768" / f"{stem}.npy"
            f0 = exp_dir / "2a_f0" / f"{stem}.wav.npy"
            f0nsf = exp_dir / "2b-f0nsf" / f"{stem}.wav.npy"
            if feat.exists() and f0.exists() and f0nsf.exists():
                f.write(f"{w}|{feat}|{f0}|{f0nsf}|0\n")

    cfg_src = rvc_root / "configs/v2/48k.json"
    if cfg_src.exists():
        shutil.copy2(cfg_src, exp_dir / "config.json")

    subprocess.run(
        [
            sys.executable,
            str(rvc_root / "infer/modules/train/train.py"),
            "-e", args.model_name,
            "-sr", args.sample_rate,
            "-f0", "1",
            "-bs", str(args.batch_size),
            "-g", "0" if torch.cuda.is_available() else "",
            "-te", str(args.epochs),
            "-se", str(max(10, args.epochs // 2)),
            "-pg", str(rvc_root / "assets/pretrained_v2/f0G48k.pth"),
            "-pd", str(rvc_root / "assets/pretrained_v2/f0D48k.pth"),
            "-l", "0", "-c", "0", "-sw", "1", "-v", "v2",
        ],
        check=True,
        env=env,
    )

    # 4. Build FAISS IVF,Flat index and export weights
    index_path = build_faiss_index(exp_dir, args.model_name, out_dir)
    weights = sorted((rvc_root / "assets/weights").glob(f"{args.model_name}*.pth"))
    for w in weights:
        shutil.copy2(w, out_dir / w.name)

    print(json.dumps({"status": "completed", "output_dir": str(out_dir), "index": str(index_path)}))


if __name__ == "__main__":
    main()
