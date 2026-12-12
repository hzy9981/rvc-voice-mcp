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
