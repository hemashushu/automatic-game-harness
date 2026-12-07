from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
from uuid import uuid4

from .memory import atomic_json

PROMPT_KINDS = ("decision", "reflection")


def normalize_prompts(prompts):
    if isinstance(prompts, str):
        return {kind: prompts for kind in PROMPT_KINDS}
    if (
        not isinstance(prompts, dict)
        or set(prompts) != set(PROMPT_KINDS)
        or not all(isinstance(prompts[kind], str) for kind in PROMPT_KINDS)
    ):
        raise ValueError("prompts must map 'decision' and 'reflection' to prompt strings")
    return {kind: prompts[kind] for kind in PROMPT_KINDS}


class Recorder:
    def __init__(self, runs_dir, prompts, metadata):
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")
        self.path = Path(runs_dir) / f"{stamp}-{uuid4().hex[:8]}"
        self.frames_dir = self.path / "frames"
        self.frames_dir.mkdir(parents=True)
        self._saved_images = set()
        prompts = normalize_prompts(prompts)
        self.prompt_hashes = {
            kind: sha256(text.encode("utf-8")).hexdigest() for kind, text in prompts.items()
        }
        for kind, text in prompts.items():
            (self.path / f"{kind}_prompt.txt").write_text(text, encoding="utf-8")
        self.log = (self.path / "events.jsonl").open("a", encoding="utf-8", buffering=1)
        self.event("run_start", prompt_sha256=self.prompt_hashes, **metadata)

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
