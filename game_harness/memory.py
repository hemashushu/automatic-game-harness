import json
from pathlib import Path
from tempfile import NamedTemporaryFile

LIMITS = {"working": 480, "episodic": 1200, "semantic": 1200}
LONG_TERM = ("episodic", "semantic")


def memory_value(value, layer):
    if value is not None and (not isinstance(value, str) or len(value) > LIMITS[layer]):
        raise ValueError(f"{layer} must be null or a string of at most {LIMITS[layer]} characters")
    return value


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
        self.layers = dict.fromkeys(LIMITS, "")
        if reset:
            self.save(self.layers)
        elif self.path.exists():
            data = json.loads(self.path.read_text(encoding="utf-8"))
            if not isinstance(data, dict) or set(data) != set(LONG_TERM):
                raise ValueError(f"Invalid memory file format: {self.path}")
            for layer in LONG_TERM:
                if not isinstance(data[layer], str):
                    raise ValueError(f"Persistent memory {layer} must be a string")
                self.layers[layer] = memory_value(data[layer], layer)

    def save(self, data):
        atomic_json(self.path, {layer: data[layer] for layer in LONG_TERM})

    def snapshot(self):
        return self.layers.copy()

    def update(self, patch):
        updated = self.layers.copy()
        for layer, value in patch.items():
            if value is not None:
                updated[layer] = memory_value(value, layer)
        changes = {
            layer: {"before": self.layers[layer], "after": value}
            for layer, value in updated.items() if value != self.layers[layer]
        }
        if any(layer in changes for layer in LONG_TERM):
            self.save(updated)
        self.layers = updated
        return changes
