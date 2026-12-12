# rvc-voice-mcp

End-to-end Retrieval-based Voice Conversion (RVC) voice cloning, Praat F0 speaker isolation, and pause-aware video dubbing MCP server.

## Features

- **`rvc_list_models`**: List available trained `.pth` voice models and FAISS `.index` files.
- **`rvc_prepare_dataset`**: Normalize audio files into mono 48kHz WAV datasets.
- **`rvc_extract_speaker_by_f0`**: Isolate target speakers from multi-speaker recordings using Praat `parselmouth` bimodal log-F0 clustering.
- **`rvc_train_model`**: Asynchronous background RVC model training + FAISS `IVF,Flat` index builder (returns `task_id`).
- **`rvc_convert_media`**: Asynchronous 60s pause-aware chunked RVC inference and lossless MP4 video remuxing (returns `task_id`).
- **`rvc_get_task_status`**: Poll background training or media conversion tasks.

## Cursor MCP Configuration

Add to `.cursor/mcp.json`:

```json
{
  "mcpServers": {
    "rvc-voice-mcp": {# rvc-voice-mcp

End-to-end Retrieval-based Voice Conversion (RVC) voice cloning, Praat F0 speaker isolation, and pause-aware video dubbing MCP server.

## Features

- **`rvc_list_models`**: List available trained `.pth` voice models and FAISS `.index` files.
- **`rvc_prepare_dataset`**: Normalize audio files into mono 48kHz WAV datasets.
- **`rvc_extract_speaker_by_f0`**: Isolate target speakers from multi-speaker recordings using Praat `parselmouth` bimodal log-F0 clustering.
- **`rvc_train_model`**: Asynchronous background RVC model training + FAISS `IVF,Flat` index builder (returns `task_id`).
- **`rvc_convert_media`**: Asynchronous 60s pause-aware chunked RVC inference and lossless MP4 video remuxing (returns `task_id`).
- **`rvc_get_task_status`**: Poll background training or media conversion tasks.

## Cursor MCP Configuration

Add to `.cursor/mcp.json`:

```json
{
  "mcpServers": {
    "rvc-voice-mcp": {
      "url": "https://rvc-voice-mcp-placeholder.run.app/mcp"
    }
  }
}
```

## Claude Desktop MCP Configuration

Add to `claude_desktop_config.json` (via `mcp-remote` for Streamable HTTP or local `stdio`):

```json
{
  "mcpServers": {
    "rvc-voice-mcp": {
      "command": "npx",
      "args": ["-y", "mcp-remote", "https://rvc-voice-mcp-placeholder.run.app/mcp"]
    }
  }
}
```

## Docker Self-Hosting

```bash
docker build -t rvc-voice-mcp .
docker run --gpus all -p 8080:8080 -v $(pwd)/workspace:/workspace rvc-voice-mcp
```

## Remote API Usage

The server exposes a **Streamable HTTP** MCP endpoint at `POST /mcp` on port `8080` (configurable via `PORT`). Set `MCP_TRANSPORT=stdio` or pass `--stdio` for local stdio mode.

---

## Studio-Grade AI Voice Cloning & Multi-Speaker Video Dubbing for AI Agents

**Keep the actor's original emotion, pacing, and breathing—while switching languages or character voices in a single prompt.**

Standard Text-to-Speech (TTS) flattens emotional delivery and breaks lip-sync timing. **Rvc Voice MCP** brings cloud-hosted **RVC v2** voice conversion, **Praat F0 multi-speaker isolation**, and **automated chunked video dubbing** directly into your AI workflow (Gemini CLI, Claude Desktop, Cursor, or custom MCP agents)—with zero local GPU setup required.

### Why Creators & Short-Drama Localization Teams Choose Rvc Voice MCP

* **Emotion & Prosody Preservation (True Speech-to-Speech):** Unlike robotic TTS, RVC v2 transfers target vocal timbre onto your source performance, preserving crying, shouting, whispering, and dramatic pauses essential for vertical short dramas (*ReelShort / DramaBox* style) and narrative YouTube channels.
* **Praat F0 Multi-Speaker Isolation:** Automatically separates overlapping dialogue and isolates target character vocals from background BGM and SFX before conversion.
* **Long-Form Chunked Video Pipeline:** Built-in silence-aware chunking processes full episodes and long-form videos seamlessly without memory timeouts or audio drift.
* **Zero-Infrastructure Cloud GPU:** Runs on dedicated Cloud Run GPU endpoints—install via `gemini extensions install https://github.com/hzy9981/rvc-voice-mcp` and start converting immediately.

### Plans & Pricing Comparison

| Feature / Quota | Free Trial (`wb-free-trial-2026`) | Creator Pro (`$9.9` One-Time / `$19.9/mo`) | Enterprise / Localization Studio (`Custom`) |
| :--- | :--- | :--- | :--- |
| **Target Audience** | Individual testers & AI developers | YouTubers, podcasters & indie creators | Short-drama studios, MCNs & dubbing agencies |
| **Max Audio / Video Duration** | Up to 60 seconds per job | **Unlimited (Chunked long-video support)** | **Unlimited + Batch episode queue** |
| **Praat F0 Multi-Speaker Isolation** | Basic single-track | **Full multi-speaker vocal isolation** | **Full isolation + custom stem routing** |
| **Custom Voice Training Epochs** | Pre-trained demo voices only | **Up to 300–500 epochs (RMVPE)** | **Custom studio-grade `.pth` + `.index` models** |
| **GPU Queue Priority** | Shared standard queue | **Priority fast-lane GPU** | **Dedicated isolated endpoint & SLA** |
| **Commercial Usage Rights** | Non-commercial evaluation | Full YouTube / TikTok / Podcast monetization | Full global distribution & broadcast rights |

> **Instant Free Trial:** Configure `RVC_MCP_API_KEY="wb-free-trial-2026"` in your MCP client to test live conversion right away.  
> **Upgrade to Pro:** Purchase on Agensi.io (`Rvc Voice MCP Pro`) or email **`hzy9981@gmail.com`** with your order receipt to receive your dedicated `pro` API key within 12 hours.

### Custom Studio & B2B Localization Services

1. **Bespoke Character Voice Model Training ($150 – $300 / voice):** Provide 5–15 minutes of clean or raw character dialogue. We handle UVR5 vocal extraction, dataset denoising, 40kHz RVC v2 training (`rmvpe` pitch extraction), and `.index` feature retrieval tuning—delivered ready-to-use under your private API key.
2. **End-to-End Short-Drama Dubbing Agent Integration ($500 – $1,500):** Custom MCP server & multi-agent pipeline connecting **Whisper ASR → Context-Aware Script Translation → Emotion-Preserving RVC Dubbing → Audio-Video Remuxing**.
3. **Private Cloud / On-Premise Deployment:** Dedicated GCP Cloud Run or self-hosted Docker deployment with strict IP/NDA protection for unreleased series and proprietary voice IP.

* **Pro Key Activation & Custom Quotes:** Email **`hzy9981@gmail.com`** (Subject: `RVC Voice MCP Pro / Studio Inquiry`) with your target language pairs, monthly episode volume, or sample audio requirements.
      "url": "https://rvc-voice-mcp-placeholder.run.app/mcp"
    }
  }
}
```

## Claude Desktop MCP Configuration

Add to `claude_desktop_config.json` (via `mcp-remote` for Streamable HTTP or local `stdio`):

```json
{
  "mcpServers": {
    "rvc-voice-mcp": {
      "command": "npx",
      "args": ["-y", "mcp-remote", "https://rvc-voice-mcp-placeholder.run.app/mcp"]
    }
  }
}
```

## Docker Self-Hosting

```bash
docker build -t rvc-voice-mcp .
docker run --gpus all -p 8080:8080 -v $(pwd)/workspace:/workspace rvc-voice-mcp
```

## Remote API Usage

The server exposes a **Streamable HTTP** MCP endpoint at `POST /mcp` on port `8080` (configurable via `PORT`). Set `MCP_TRANSPORT=stdio` or pass `--stdio` for local stdio mode.
