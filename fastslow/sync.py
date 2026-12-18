"""Copy the results directory to a private Hugging Face dataset repository."""
from __future__ import annotations

import os
import threading
import time
from typing import Optional


def upload(results_dir: str, repo_id: str, path_in_repo: str, message: str = "Update results") -> bool:
    try:
        from huggingface_hub import HfApi

        api = HfApi()
        api.create_repo(repo_id, repo_type="dataset", private=True, exist_ok=True)
        api.upload_folder(folder_path=results_dir, repo_id=repo_id, repo_type="dataset",
                          path_in_repo=path_in_repo, commit_message=message)
        return True
    except Exception as exc:  # network or auth problems must not stop the experiment
        print(f"[sync] upload failed: {type(exc).__name__}: {exc}")
        return False


class PeriodicSync:
    """Uploads every ``minutes`` in a background thread, and on demand."""

    def __init__(self, results_dir: str, repo_id: Optional[str], path_in_repo: str, minutes: float = 30):
        self.results_dir, self.repo_id, self.path = results_dir, repo_id, path_in_repo
        self.interval = minutes * 60
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self.last_ok: Optional[float] = None
        self._thread: Optional[threading.Thread] = None

    def start(self) -> None:
        if not self.repo_id:
            return
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def _loop(self) -> None:
        while not self._stop.wait(self.interval):
            self.now("Periodic upload")

    def now(self, message: str) -> bool:
        if not self.repo_id or not os.path.isdir(self.results_dir):
            return False
        with self._lock:
            ok = upload(self.results_dir, self.repo_id, self.path, message)
            if ok:
                self.last_ok = time.time()
            return ok

    def stop(self) -> None:
        self._stop.set()
