from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
from uuid import uuid4

from .memory import atomic_json


class Recorder:
    def __init__(self, runs_dir, prompt, metadata):
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")
        self.path = Path(runs_dir) / f"{stamp}-{uuid4().hex[:8]}"
        self.frames_dir = self.path / "frames"
        self.frames_dir.mkdir(parents=True)
        self._saved_images = set()
        self.prompt_hash = sha256(prompt.encode("utf-8")).hexdigest()
        (self.path / "system_prompt.txt").write_text(prompt, encoding="utf-8")
        self.log = (self.path / "events.jsonl").open("a", encoding="utf-8", buffering=1)
        self.event("run_start", prompt_sha256=self.prompt_hash, **metadata)

    def event(self, kind, **data):
        entry = {"event": kind, "time": datetime.now(timezone.utc).isoformat(), **data}
        self.log.write(json.dumps(entry, ensure_ascii=False) + "\n")

    def image(self, png):
        filename = sha256(png).hexdigest() + ".png"
        if filename not in self._saved_images:
            path = self.frames_dir / filename
            if not path.exists():
                path.write_bytes(png)
            self._saved_images.add(filename)
        return f"frames/{filename}"

    def finish(self, summary):
        try:
            self.event("run_end", summary=summary)
            atomic_json(self.path / "summary.json", summary)
        finally:
            self.log.close()
