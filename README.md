# TTS MCP Server

Text-to-Speech MCP server using MLX Audio and the Qwen3-TTS-12Hz-1.7B-CustomVoice-bf16 model.

## Installation

```bash
uv pip install .
```

## Usage

### Run the server

```bash
# Using the installed script
uv run tts-server

# Or directly with Python
uv run python -m tts_server.server
```

The server will run on `http://localhost:8000/mcp` by default.

### Testing with MCP Inspector

```bash
npx -y @modelcontextprotocol/inspector
```

Then connect to `http://localhost:8000/mcp`.

### Workflow

1. **Generate Audio**: Create an async TTS task
   ```
   Call: generate_tts(text="Hello, this is a test.", voice_path="/path/to/voice.wav")
   Returns: {"task_id": "uuid...", "status": "pending"}
   ```

2. **Monitor Progress**: Poll for task status
   ```
   Call: check_task(task_id="uuid...")
   Returns: {"task_id": "...", "status": "processing"}
   ```

3. **Get Result**: When completed, retrieve the file path
   ```
   Call: check_task(task_id="uuid...")
   Returns: {"task_id": "...", "status": "completed", "output_path": "/absolute/path/to/audio.wav"}
   ```

4. **Access Audio**: Read the file using the absolute path returned

### Available Tools

- `generate_tts`: Generate audio from text (async, returns task_id)
  - `text` (required): The text to convert to speech
  - `voice_path` (optional): Path to audio file for voice cloning

- `check_task`: Check the status of a TTS generation task
  - `task_id` (required): The ID of the task to check

- `list_tasks`: List all TTS tasks

### Available Resources

- `tts://info`: Get information about the TTS server and model
- `tts://status`: Get current server status and task statistics

## Model

This server uses MLX Audio and the [Qwen3-TTS-12Hz-1.7B-CustomVoice-bf16](https://huggingface.co/mlx-community/Qwen3-TTS-12Hz-1.7B-CustomVoice-bf16) model from Hugging Face.

## Output

Generated audio files are saved to `~/tts_outputs/` with the task ID as the filename (e.g., `uuid.wav`).

## Requirements

- Python 3.10+
- MLX Audio
- MCP Python SDK
