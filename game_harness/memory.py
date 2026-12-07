import json
from pathlib import Path
from tempfile import NamedTemporaryFile

WORKING_LIMIT = 480
NOTE_LIMIT = 360
MAX_NOTES = 12
MAX_OPS = 4
LONG_TERM = ("episodic", "semantic")
ALL_LAYERS = ("working", "episodic", "semantic")
PREFIXES = {"episodic": "e", "semantic": "s"}


def clip_text(text, limit):
    if len(text) <= limit:
        return text
    return text[:limit].rstrip()


def working_value(value):
    if value is None:
        return None
    if not isinstance(value, str):
        raise ValueError("working must be null or a string")
    return clip_text(value, WORKING_LIMIT)


def note_text(value, layer):
    if not isinstance(value, str):
        raise ValueError(f"{layer} note text must be a string")
    text = value.strip()
    if not text:
        raise ValueError(f"{layer} note text must be nonblank")
    return clip_text(text, NOTE_LIMIT)


def atomic_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile("w", dir=path.parent, encoding="utf-8", delete=False) as tmp:
        temporary_path = Path(tmp.name)
        try:
            json.dump(data, tmp, ensure_ascii=False, indent=2)
            tmp.write("\n")
            tmp.close()
            temporary_path.replace(path)
        finally:
            temporary_path.unlink(missing_ok=True)


class Memory:
    def __init__(self, path, reset=False):
        self.path = Path(path)
        self.layers = {"working": "", "episodic": [], "semantic": []}
        self._next_id = {layer: 1 for layer in LONG_TERM}
        if reset:
            self.save(self.layers)
        elif self.path.exists():
            data = json.loads(self.path.read_text(encoding="utf-8"))
            if not isinstance(data, dict) or set(data) != set(LONG_TERM):
                raise ValueError(f"Invalid memory file format: {self.path}")
            for layer in LONG_TERM:
                notes = data[layer]
                if not isinstance(notes, list) or len(notes) > MAX_NOTES:
                    raise ValueError(f"Persistent memory {layer} must be a list of at most {MAX_NOTES} notes")
                seen_ids = set()
                validated = []
                for item in notes:
                    if not isinstance(item, dict) or set(item) != {"id", "text"}:
                        raise ValueError(f"Persistent memory {layer} note must have id and text")
                    nid = item["id"]
                    if not isinstance(nid, str) or not nid.strip() or nid in seen_ids:
                        raise ValueError(f"Persistent memory {layer} note id must be a unique nonblank string")
                    seen_ids.add(nid)
                    validated.append({"id": nid, "text": note_text(item["text"], layer)})
                self.layers[layer] = validated
                prefix = PREFIXES[layer]
                max_num = max(
                    (int(nid[len(prefix):]) for nid in seen_ids
                     if nid.startswith(prefix) and nid[len(prefix):].isdigit()),
                    default=0,
                )
                self._next_id[layer] = max_num + 1

    def save(self, data):
        atomic_json(self.path, {layer: data[layer] for layer in LONG_TERM})

    def snapshot(self):
        return {
            "working": self.layers["working"],
            "episodic": [note.copy() for note in self.layers["episodic"]],
            "semantic": [note.copy() for note in self.layers["semantic"]],
        }

    def _apply_patch(self, patch):
        if not isinstance(patch, dict) or not set(patch).issubset(set(ALL_LAYERS)):
            raise ValueError(f"memory patch keys must be a subset of {', '.join(ALL_LAYERS)}")
        updated = self.snapshot()
        next_ids = self._next_id.copy()
        if "working" in patch and patch["working"] is not None:
            updated["working"] = working_value(patch["working"])
        for layer in LONG_TERM:
            ops = patch.get(layer)
            if ops is None:
                continue
            if isinstance(ops, list):
                ops = {"add": ops}
            if not isinstance(ops, dict) or not set(ops).issubset({"add", "update", "remove"}):
                raise ValueError(f"{layer} patch keys must be a subset of add, update, and remove")
            remove_list = ops.get("remove", [])
            update_list = ops.get("update", [])
            add_list = ops.get("add", [])
            if not isinstance(remove_list, list):
                raise ValueError(f"{layer}.remove must be a list of note IDs")
            if not isinstance(update_list, list):
                raise ValueError(f"{layer}.update must be a list of note updates")
            if not isinstance(add_list, list):
                raise ValueError(f"{layer}.add must be a list of notes")
            remove_list = remove_list[:MAX_OPS]
            update_list = update_list[:MAX_OPS]
            add_list = add_list[:MAX_OPS]

            remove_set = set()
            for nid in remove_list:
                if not isinstance(nid, str) or not nid.strip():
                    raise ValueError(f"{layer}.remove entries must be nonblank strings")
                remove_set.add(nid)

            notes = [note for note in updated[layer] if note["id"] not in remove_set]
            notes_by_id = {note["id"]: note for note in notes}
            upsert_texts = []
            for item in update_list:
                if not isinstance(item, dict) or set(item) != {"id", "text"}:
                    raise ValueError(f"{layer}.update entries must have id and text")
                nid = item["id"]
                if not isinstance(nid, str) or not nid.strip():
                    raise ValueError(f"{layer}.update id must be a nonblank string")
                text = note_text(item["text"], layer)
                if nid in remove_set:
                    continue
                if nid in notes_by_id:
                    note = notes_by_id[nid]
                    note["text"] = text
                    notes.remove(note)
                    notes.append(note)
                else:
                    upsert_texts.append(text)

            add_texts = []
            for raw in add_list:
                if isinstance(raw, dict) and set(raw) in ({"text"}, {"id", "text"}):
                    add_texts.append(note_text(raw["text"], layer))
                elif isinstance(raw, str):
                    add_texts.append(note_text(raw, layer))
                else:
                    raise ValueError(f"{layer}.add entries must be strings")
            existing_texts = {note["text"] for note in notes}
            prefix = PREFIXES[layer]
            for text in [*upsert_texts, *add_texts]:
                if text not in existing_texts:
                    notes.append({"id": f"{prefix}{next_ids[layer]}", "text": text})
                    next_ids[layer] += 1
                    existing_texts.add(text)
            if len(notes) > MAX_NOTES:
                notes = notes[-MAX_NOTES:]
            updated[layer] = notes
        return updated, next_ids

    def validate_patch(self, patch):
        self._apply_patch(patch)

    def update(self, patch):
        before = self.snapshot()
        updated, next_ids = self._apply_patch(patch)
        changes = {
            layer: {"before": before[layer], "after": updated[layer]}
            for layer in ALL_LAYERS if updated[layer] != before[layer]
        }
        if any(layer in changes for layer in LONG_TERM):
            self.save(updated)
        self.layers = updated
        self._next_id = next_ids
        return changes
