import asyncio
import logging
from pathlib import Path
from typing import Optional

from mcp.server.fastmcp import Context, FastMCP
from mcp.server.session import ServerSession

from .task_manager import Task, TaskManager, TaskStatus

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

MODEL_ID = "mlx-community/Qwen3-TTS-12Hz-1.7B-CustomVoice-bf16"
OUTPUT_DIR = Path.home() / "tts_outputs"
OUTPUT_DIR.mkdir(exist_ok=True)

_model = None
_model_lock = asyncio.Lock()

# Voice database with language information
VOICE_DATABASE = {
    "serena": {
        "name": "苏瑶 Serena",
        "language": "Chinese",
        "lang_code": "zh",
        "sample_text": "其实我真的有发现，我是一个特别善于观察别人情绪的人。",
        "sample_duration": "00:04",
    },
    "uncle_fu": {
        "name": "福伯 Uncle Fu",
        "language": "Chinese",
        "lang_code": "zh",
        "sample_text": "其实我真的有发现，我是一个特别善于观察别人情绪的人。",
        "sample_duration": "00:05",
    },
    "vivian": {
        "name": "十三 Vivian",
        "language": "Chinese",
        "lang_code": "zh",
        "sample_text": "其实我真的有发现，我是一个特别善于观察别人情绪的人。",
        "sample_duration": "00:05",
    },
    "aiden": {
        "name": "艾登 Aiden",
        "language": "English",
        "lang_code": "en",
        "sample_text": 'Then by the end of the movie, when Dorothy clicks her heels and says, "There\'s no place like home," I got a little bit teary, I\'ll admit. You know, I don\'t even know why—I just, I just felt.',
        "sample_duration": "00:15",
    },
    "ryan": {
        "name": "甜茶 Ryan",
        "language": "English",
        "lang_code": "en",
        "sample_text": 'Then by the end of the movie, when Dorothy clicks her heels and says, "There\'s no place like home," I got a little bit teary, I\'ll admit. You know, I don\'t even know why—I just, I just felt.',
        "sample_duration": "00:14",
    },
    "ono_anna": {
        "name": "小野杏 Ono Anna",
        "language": "Japanese",
        "lang_code": "ja",
        "sample_text": "やばい、明日のプレゼン資料まだ完成してない… 助けて！",
        "sample_duration": "00:00",
    },
    "sohee": {
        "name": "素熙 Sohee",
        "language": "Korean",
        "lang_code": "ko",
        "sample_text": "야, 오늘 점심에 뭐 먹을지 생각해 봤어? 근처에 새로 생긴 분식집 어때?",
        "sample_duration": "00:06",
    },
    "dylan": {
        "name": "晓东 Dylan",
        "language": "Chinese Dialect - Beijing Dialect",
        "lang_code": "zh",
        "sample_text": "我们就在山上啊，就是其实也没什么，就是在土坡上跑来跑去，然后谁捡个那个嗯比较威风的棍儿，完了我们就就瞎打，呃要不就是什么掏个洞啊什么的。",
        "sample_duration": "00:13",
    },
    "eric": {
        "name": "程川 Eric",
        "language": "Chinese Dialect - Sichuan Dialect",
        "lang_code": "zh",
        "sample_text": "你龟儿太过分了，把我的东西都搞坏了，还晓不晓得认错，硬是要把我整冒火你才安逸嗦，莫再烦老子爬球开。",
        "sample_duration": "00:09",
    },
}

DEFAULT_VOICES_BY_LANG = {
    "zh": "serena",
    "en": "aiden",
    "ja": "ono_anna",
    "ko": "sohee",
}


async def get_model():
    """Load and cache the TTS model."""
    global _model
    async with _model_lock:
        if _model is None:
            logger.info(f"Loading TTS model from {MODEL_ID}...")
            try:
                from mlx_audio.tts.utils import load_model

                _model = await asyncio.to_thread(load_model, MODEL_ID)
                logger.info("TTS model loaded successfully")
            except Exception as e:
                logger.error(f"Failed to load TTS model: {e}")
                raise
        return _model


async def process_tts_task(task: Task):
    """Process TTS generation in background."""
    try:
        from mlx_audio.tts.generate import generate_audio
        
        task.status = TaskStatus.PROCESSING
        logger.info(f"Processing task {task.task_id}: {task.text[:50]}...")
        
        model = await get_model()
        output_prefix = str(task.output_dir / task.task_id)
        
        # Find existing files before generation
        existing_files = set(task.output_dir.glob("*.wav"))
        
        # Build kwargs for generate_audio
        generate_kwargs = {
            "model": model,
            "text": task.text,
            "file_prefix": output_prefix,
            "audio_format": "wav",
            "verbose": False,
        }
        
        # Add voice or ref_audio
        if task.voice_path:
            generate_kwargs["ref_audio"] = str(task.voice_path)
        elif task.voice:
            generate_kwargs["voice"] = task.voice
        else:
            generate_kwargs["voice"] = "serena"
        
        # Add lang_code if specified (independent of voice selection)
        if task.lang_code:
            generate_kwargs["lang_code"] = task.lang_code
            logger.info(f"Using lang_code: {task.lang_code}")
        
        await asyncio.to_thread(generate_audio, **generate_kwargs)
        
        # Find the newly generated file
        current_files = set(task.output_dir.glob("*.wav"))
        new_files = current_files - existing_files
        
        if new_files:
            # Use the newly created file
            output_file = sorted(new_files, key=lambda p: p.stat().st_mtime)[-1]
        else:
            # Fallback: try the expected filename pattern
            expected_file = Path(f"{output_prefix}.wav")
            if expected_file.exists():
                output_file = expected_file
            else:
                # Try to find any file starting with the task_id
                matching_files = list(task.output_dir.glob(f"{task.task_id}*.wav"))
                if matching_files:
                    output_file = sorted(matching_files, key=lambda p: p.stat().st_mtime)[-1]
                else:
                    raise FileNotFoundError(f"Could not find generated audio file for task {task.task_id}")
        
        task.output_path = output_file
        task.status = TaskStatus.COMPLETED
        task.completed_at = task.created_at.replace()
        logger.info(f"Task {task.task_id} completed: {output_file}")
        
    except Exception as e:
        task.status = TaskStatus.FAILED
        task.error_message = str(e)
        task.completed_at = task.created_at.replace()
        logger.error(f"Task {task.task_id} failed: {e}")


mcp = FastMCP(
    "Qwen3 TTS Server",
    instructions="Text-to-Speech server using MLX Audio and Qwen3-TTS",
)


@mcp.tool()
async def generate_tts(
    text: str,
    ctx: Context[ServerSession, None],
    voice: Optional[str] = None,
    voice_path: Optional[str] = None,
    lang_code: Optional[str] = None,
) -> dict:
    """Generate audio from text using Qwen3-TTS model.
    
    This creates an async task and returns the task ID immediately.
    Tasks are processed sequentially in a queue to ensure thread safety.
    Poll the task status using the check_task tool.
    
    Args:
        text: The text to convert to speech
        voice: Optional voice name. Available: serena, vivian, uncle_fu, ryan, aiden, ono_anna, sohee, eric, dylan
               If not specified, auto-selected based on lang_code or defaults to serena.
        voice_path: Optional path to audio file for voice cloning (overrides voice)
        lang_code: Optional language code for the TTS model (e.g., 'ja', 'en', 'zh', 'ko').
                  This is passed directly to the model and is independent of voice selection.
    
    Returns:
        Dictionary with task_id and status
    """
    await ctx.info(f"Creating TTS task for: {text[:50]}...")
    
    voice_file = Path(voice_path) if voice_path else None
    
    task = TaskManager.create_task(text, OUTPUT_DIR, voice_file)
    
    # Store lang_code in task (independent of voice selection)
    if lang_code:
        task.lang_code = lang_code
        await ctx.info(f"Using lang_code: {lang_code}")
    
    if voice_file:
        # Voice cloning - no need to set voice
        selected_voice = None
    else:
        # Select voice: explicit voice > auto from lang_code > default
        if voice and voice in VOICE_DATABASE:
            selected_voice = voice
        elif lang_code and lang_code in DEFAULT_VOICES_BY_LANG:
            selected_voice = DEFAULT_VOICES_BY_LANG[lang_code]
        else:
            selected_voice = "serena"
        
        task.voice = selected_voice
        await ctx.info(f"Selected voice: {VOICE_DATABASE[selected_voice]['name']} ({selected_voice})")
    
    # Start worker if not running
    await TaskManager.start_worker(process_tts_task)
    
    # Add task to queue (processed sequentially)
    TaskManager.queue_task(task)
    
    await ctx.info(f"Task created with ID: {task.task_id} (queued for processing)")
    
    return {
        "task_id": task.task_id,
        "status": task.status.value,
        "voice": selected_voice,
        "lang_code": lang_code,
        "message": "Task created and queued. Use check_task to monitor progress.",
    }


@mcp.tool()
async def check_task(
    task_id: str,
    ctx: Context[ServerSession, None],
) -> dict:
    """Check the status of a TTS generation task.

    Args:
        task_id: The ID of the task to check

    Returns:
        Dictionary with task status and output_path if completed
    """
    await ctx.info(f"Checking task status: {task_id}")

    task = TaskManager.get_task(task_id)

    if not task:
        return {
            "error": "Task not found",
            "task_id": task_id,
        }

    return task.to_dict()


@mcp.tool()
async def list_tasks(
    ctx: Context[ServerSession, None],
) -> list[dict]:
    """List all TTS tasks.
    
    Returns:
        List of task dictionaries
    """
    await ctx.info("Listing all tasks...")
    return TaskManager.list_tasks()


@mcp.tool()
async def list_voices(
    ctx: Context[ServerSession, None],
) -> dict:
    """List available voices for TTS model with detailed information.
    
    Returns:
        Dictionary with available voice information including languages and samples
    """
    await ctx.info("Fetching available voices...")
    
    voices_list = []
    for voice_id, info in VOICE_DATABASE.items():
        voices_list.append({
            "id": voice_id,
            "name": info["name"],
            "language": info["language"],
            "lang_code": info["lang_code"],
            "sample_text": info["sample_text"],
            "sample_duration": info["sample_duration"],
        })
    
    return {
        "default_voice": "serena",
        "default_voices_by_language": DEFAULT_VOICES_BY_LANG,
        "available_voices": voices_list,
        "voice_ids": list(VOICE_DATABASE.keys()),
        "model": MODEL_ID,
        "custom_voice": "You can provide custom voice audio for voice cloning using voice_path parameter",
        "usage_hint": "Use lang_code parameter (zh, en, ja, ko) for automatic voice selection based on language, or specify voice explicitly.",
    }


@mcp.resource("tts://info")
def get_tts_info() -> str:
    """Get information about the TTS server and model."""
    voices_info = "\n\nAvailable Voices by Language:\n"
    
    # Group voices by language
    by_language = {}
    for voice_id, info in VOICE_DATABASE.items():
        lang = info["language"]
        if lang not in by_language:
            by_language[lang] = []
        by_language[lang].append(f"  - {info['name']}: \"{info['sample_text'][:50]}...\" ({info['sample_duration']})")
    
    for lang, voices in by_language.items():
        voices_info += f"\n{lang}:\n" + "\n".join(voices)
    
    return f"""Qwen3 TTS Server Information

Model: {MODEL_ID}
Output Directory: {OUTPUT_DIR}

Features:
- Asynchronous text-to-speech conversion
- Custom voice cloning support
- High quality audio output (12kHz)
- Polling-based task status monitoring
- Automatic voice selection by language (zh, en, ja, ko)
{voices_info}

Usage:
1. Use list_voices to see all available voices with language info
2. Use generate_tts with lang_code parameter for auto voice selection:
   - lang_code="zh" → Chinese voice (serena)
   - lang_code="en" → English voice (aiden)
   - lang_code="ja" → Japanese voice (ono_anna)
   - lang_code="ko" → Korean voice (sohee)
3. Or specify voice explicitly (e.g., voice="vivian")
4. Use check_task to monitor progress
5. When completed, output_path contains the absolute path to the audio file"""


@mcp.resource("tts://status")
def get_server_status() -> str:
    """Get current server status."""
    tasks = TaskManager.list_tasks()
    pending = sum(1 for t in tasks if t["status"] == "pending")
    processing = sum(1 for t in tasks if t["status"] == "processing")
    completed = sum(1 for t in tasks if t["status"] == "completed")
    failed = sum(1 for t in tasks if t["status"] == "failed")

    return f"""TTS Server Status

Model ID: {MODEL_ID}
Output Directory: {OUTPUT_DIR}

Task Statistics:
- Total: {len(tasks)}
- Pending: {pending}
- Processing: {processing}
- Completed: {completed}
- Failed: {failed}"""


def main():
    mcp.run(transport="streamable-http")


if __name__ == "__main__":
    main()
