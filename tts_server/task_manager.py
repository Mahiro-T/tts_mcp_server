import asyncio
import uuid
from datetime import datetime
from enum import Enum
from pathlib import Path
from typing import Optional

class TaskStatus(str, Enum):
    PENDING = "pending"
    PROCESSING = "processing"
    COMPLETED = "completed"
    FAILED = "failed"


class Task:
    def __init__(
        self,
        task_id: str,
        text: str,
        output_dir: Path,
        voice_path: Optional[Path] = None,
    ):
        self.task_id = task_id
        self.text = text
        self.status = TaskStatus.PENDING
        self.voice_path = voice_path
        self.voice: Optional[str] = None
        self.lang_code: Optional[str] = None
        self.output_dir = output_dir
        self.output_path: Optional[Path] = None
        self.error_message: Optional[str] = None
        self.created_at = datetime.now()
        self.completed_at: Optional[datetime] = None

    def to_dict(self) -> dict:
        result = {
            "task_id": self.task_id,
            "status": self.status.value,
            "created_at": self.created_at.isoformat(),
        }
        if self.output_path:
            result["output_path"] = str(self.output_path.absolute())
        if self.error_message:
            result["error"] = self.error_message
        if self.completed_at:
            result["completed_at"] = self.completed_at.isoformat()
        return result


class TaskManager:
    _instance = None
    _tasks: dict[str, Task] = {}
    _task_queue: Optional[asyncio.Queue] = None
    _processing_lock: Optional[asyncio.Lock] = None
    _worker_task: Optional[asyncio.Task] = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._task_queue = asyncio.Queue()
            cls._processing_lock = asyncio.Lock()
        return cls._instance

    @classmethod
    def _ensure_initialized(cls):
        """Ensure class variables are initialized."""
        if cls._task_queue is None:
            cls._task_queue = asyncio.Queue()
        if cls._processing_lock is None:
            cls._processing_lock = asyncio.Lock()

    @classmethod
    async def start_worker(cls, process_func):
        """Start the worker task to process queue."""
        cls._ensure_initialized()
        if cls._worker_task is None or cls._worker_task.done():
            cls._worker_task = asyncio.create_task(cls._worker_loop(process_func))

    @classmethod
    async def _worker_loop(cls, process_func):
        """Worker loop that processes tasks sequentially."""
        cls._ensure_initialized()
        while True:
            task = await cls._task_queue.get()
            if task is None:
                break
            async with cls._processing_lock:
                try:
                    await process_func(task)
                except Exception as e:
                    task.status = TaskStatus.FAILED
                    task.error_message = str(e)
                    task.completed_at = datetime.now()
            cls._task_queue.task_done()

    @classmethod
    def queue_task(cls, task: Task):
        """Add task to the processing queue."""
        cls._ensure_initialized()
        cls._task_queue.put_nowait(task)

    @classmethod
    def create_task(
        cls,
        text: str,
        output_dir: Path,
        voice_path: Optional[Path] = None,
    ) -> Task:
        task_id = str(uuid.uuid4())
        task = Task(task_id, text, output_dir, voice_path)
        cls._tasks[task_id] = task
        return task

    @classmethod
    def get_task(cls, task_id: str) -> Optional[Task]:
        return cls._tasks.get(task_id)

    @classmethod
    def list_tasks(cls) -> list[dict]:
        return [task.to_dict() for task in cls._tasks.values()]

    @classmethod
    def cleanup_old_tasks(cls, max_age_hours: int = 24):
        from datetime import timedelta

        cutoff = datetime.now() - timedelta(hours=max_age_hours)
        to_remove = [
            task_id
            for task_id, task in cls._tasks.items()
            if task.status in (TaskStatus.COMPLETED, TaskStatus.FAILED)
            and task.completed_at
            and task.completed_at < cutoff
        ]
        for task_id in to_remove:
            del cls._tasks[task_id]
