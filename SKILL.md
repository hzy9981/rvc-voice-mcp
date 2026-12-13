---
name: rvc-voice-mcp
description: Local-first RVC v2 voice conversion, Praat F0 multi-speaker isolation, and video audio dubbing workflow for AI agents.
---

# RVC Voice Conversion & Speaker Isolation Skill

Run end-to-end Retrieval-based Voice Conversion (RVC v2), Praat fundamental frequency (F0) speaker isolation, chunked audio inference, and video track dubbing directly on your local machine using your own `.pth` and `.index` voice models.

## Prerequisites (Local Environment)

1. **System & Python Dependencies**:
   - Python 3.10 or 3.11
   - `ffmpeg` installed and available in `PATH`
   - Install Python packages included in this skill:
     ```bash
     pip install -r scripts/requirements.txt
     ```
2. **Local RVC v2 Codebase & Model Weights**:
   - Clone the open-source RVC repository and download the standard `hubert_base.pt` and `rmvpe.pt` base weights:
     ```bash
     git clone --depth 1 https://github.com/RVC-Project/Retrieval-based-Voice-Conversion-WebUI.git
     export RVC_ROOT=$(pwd)/Retrieval-based-Voice-Conversion-WebUI
     ```
   - Place your own trained RVC `.pth` checkpoint (and optional `.index` file) in a local directory (e.g., `./models/speaker.pth`).

---

## Primary Workflow: Local CLI Execution

Always execute voice conversion and video dubbing locally using `scripts/local_rvc_pipeline.py`.

### 1. Convert an Audio File Locally

```bash
python3 scripts/local_rvc_pipeline.py \
  --input ./input/dialogue.wav \
  --output ./output/converted.wav \
  --model ./models/speaker.pth \
  --index ./models/speaker.index \
  --pitch 0 \
  --index-rate 0.75
```

### 2. Isolate Target Speaker (Praat F0) & Dub MP4 Video

To remove a co-host or secondary speaker by pitch before converting the primary speaker's voice and muxing the new audio back into the original `.mp4` video stream:

```bash
python3 scripts/local_rvc_pipeline.py \
  --input ./input/podcast_clip.mp4 \
  --output ./output/dubbed_clip.mp4 \
  --model ./models/speaker.pth \
  --index ./models/speaker.index \
  --isolate male \
  --f0-threshold 165.0 \
  --chunk-sec 60
```

### Parameters Reference

| Flag | Default | Description |
| :--- | :--- | :--- |
| `--input` | *(Required)* | Path to local audio (`.wav`, `.mp3`, `.m4a`) or video (`.mp4`, `.mov`). |
| `--output` | *(Required)* | Destination path for converted `.wav` or dubbed `.mp4`. |
| `--model` | *(Required)* | Path to local RVC v2 `.pth` weight file. |
| `--index` | `""` | Path to local FAISS `.index` feature file for timbre similarity. |
| `--isolate` | `all` | Speaker filter mode via Praat F0 analysis: `all`, `male`, or `female`. |
| `--f0-threshold` | `165.0` | Fundamental frequency cutoff (Hz) separating male vs. female voices. |
| `--pitch` | `0` | Semitone pitch shift (`+12` male-to-female, `-12` female-to-male, `0` same range). |
| `--index-rate` | `0.75` | Feature index retrieval blend ratio (`0.0` to `1.0`). |
| `--chunk-sec` | `60` | Chunk window in seconds to prevent GPU VRAM out-of-memory on long media. |

---

## Optional: Self-Hosted Local MCP Server

If you prefer calling these tools over the Model Context Protocol (`stdio`) from Claude Desktop, Cursor, or Gemini CLI on your own machine, launch the open-source MCP server locally using your own workspace directory:

```json
{
  "mcpServers": {
    "rvc-voice-mcp": {
      "command": "python3",
      "args": ["src/rvc_mcp/server.py"],
      "env": {
        "MCP_TRANSPORT": "stdio",
        "RVC_WORKSPACE": "./workspace",
        "RVC_ROOT": "./Retrieval-based-Voice-Conversion-WebUI"
      }
    }
  }
}
```
