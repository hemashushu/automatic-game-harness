from abc import ABC, abstractmethod
import binascii
from collections import Counter
import json
import math
from pathlib import Path
import re
from tempfile import NamedTemporaryFile
import zlib

from .observation import decode_scene_signature, scene_signature_similarity

SCHEMA_VERSION = 3
WORKING_LIMIT = 480
TITLE_LIMIT = 120
NOTE_LIMIT = 500
GOAL_TITLE_LIMIT = 100
GOAL_NOTES_LIMIT = 240
SNIPPET_LIMIT = 140
MAX_ENTRIES_PER_CATEGORY = 200
MAX_TAGS = 6
MAX_EVIDENCE_IDS = 6
MAX_SCENE_SIGS = 3
MAX_SCENE_RECALL = 3
MAX_SLOW_SCENE_MATCHES = 5
SCENE_RECALL_MIN_SIMILARITY = 0.86
SCENE_SIG_DEDUP_SIMILARITY = 0.97
SCENE_SIG_ATTACH_SIMILARITY = 0.80
MAX_GOALS = 6
MAX_PINNED = 5
MAX_TOOL_CALLS_PER_ROUND = 6
CATEGORIES = ("knowledge", "skills", "episodes")
PREFIXES = {"knowledge": "k", "skills": "s", "episodes": "e"}
STATUSES = ("hypothesis", "verified", "contradicted")
GOAL_STATUSES = ("active", "completed", "blocked")
MEMORY_TOOL_NAMES = (
    "memory_search",
    "memory_get",
    "memory_upsert",
    "memory_delete",
    "goal_update",
    "pin_context",
)
READ_ONLY_TOOLS = frozenset({"memory_search", "memory_get"})


_FRAME_NUM = r"(?:\bframes?\s*(?:=|#)?\s*\d+(?:\s*(?:[-–—~]|to)\s*#?\d+)?\+?|第\s*\d+(?:\s*[-–—~到至]\s*\d+)?\s*帧)"
_FRAME_PREP = r"(?:at|on|in|by|near|around|after|before|from|until|since|during)\s+"
_PAREN_ONLY_FRAME_RE = re.compile(r"\s*\(\s*(?:" + _FRAME_PREP + r")?" + _FRAME_NUM + r"\s*\)", re.IGNORECASE)
_PAREN_TRAILING_FRAME_RE = re.compile(r"\s*[,;]\s*(?:" + _FRAME_PREP + r")?" + _FRAME_NUM + r"(?=\s*\))", re.IGNORECASE)
_PAREN_LEADING_FRAME_RE = re.compile(r"(?<=\()\s*(?:" + _FRAME_PREP + r")?" + _FRAME_NUM + r"\s*[,;]\s*", re.IGNORECASE)
_LEADING_PREP_FRAME_RE = re.compile(r"(?:^|(?<=[.!?;]\s))" + _FRAME_PREP + _FRAME_NUM + r"\s*[,:]?\s*", re.IGNORECASE)
_INLINE_PREP_FRAME_RE = re.compile(r"(?:,\s*)?\s*\b" + _FRAME_PREP + _FRAME_NUM, re.IGNORECASE)
_BARE_FRAME_RE = re.compile(_FRAME_NUM, re.IGNORECASE)
_FRAME_TAG_RE = re.compile(r"^frames?[-_]?\d+(?:[-_]\d+)?\+?$", re.IGNORECASE)


def _strip_frame_refs(text):
    """Remove absolute frame references (e.g. 'Frame 160') while preserving durations (e.g. '12 frames')."""
    cleaned = text
    for pattern in (
        _PAREN_ONLY_FRAME_RE,
        _PAREN_TRAILING_FRAME_RE,
        _PAREN_LEADING_FRAME_RE,
        _LEADING_PREP_FRAME_RE,
        _INLINE_PREP_FRAME_RE,
        _BARE_FRAME_RE,
    ):
        cleaned = pattern.sub("", cleaned)
    cleaned = re.sub(r"\(\s*\)", "", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned)
    cleaned = re.sub(r"\s+([,.;:!])", r"\1", cleaned)
    cleaned = re.sub(r",\s*([,.;:!?])", r"\1", cleaned)
    cleaned = re.sub(r":\s*:", ":", cleaned)
    return cleaned.strip().strip(",;").strip()


def clip_text(text, limit):
    if len(text) <= limit:
        return text
    return text[:limit].rstrip()


def working_value(value):
    if value is None:
        return None
    if not isinstance(value, str):
        raise ValueError("working must be null or a string")
    return clip_text(_strip_frame_refs(value), WORKING_LIMIT)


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


def _tokenize(text):
    return re.findall(r"[a-z0-9]+", text.lower())


def _normalize_tags(tags):
    if tags is None:
        return []
    if not isinstance(tags, (list, tuple)):
        raise ValueError("tags must be a list of strings")
    result = []
    seen = set()
    for raw in tags:
        if not isinstance(raw, str):
            raise ValueError("tags entries must be strings")
        tag = clip_text(raw.strip().lower(), 32)
        if tag and not _FRAME_TAG_RE.match(tag) and tag not in seen:
            seen.add(tag)
            result.append(tag)
            if len(result) >= MAX_TAGS:
                break
    return result


def _normalize_evidence_ids(ids):
    if ids is None:
        return []
    if not isinstance(ids, (list, tuple)):
        raise ValueError("evidence_ids must be a list of strings")
    result = []
    seen = set()
    for raw in ids:
        if not isinstance(raw, str):
            raise ValueError("evidence_ids entries must be strings")
        eid = raw.strip()
        if eid and eid not in seen:
            seen.add(eid)
            result.append(eid)
            if len(result) >= MAX_EVIDENCE_IDS:
                break
    return result


def _derive_title(text):
    first_line = text.strip().splitlines()[0].strip() if text.strip() else ""
    return clip_text(first_line, min(TITLE_LIMIT, 60))


def _normalize_title_key(title):
    return " ".join(title.strip().lower().split())


def _normalize_text(value, field_name):
    if not isinstance(value, str):
        raise ValueError(f"{field_name} must be a string")
    text = _strip_frame_refs(" ".join(value.split()))
    if not text:
        raise ValueError(f"{field_name} must be nonblank")
    return clip_text(text, NOTE_LIMIT)


def _normalize_status(value, category):
    if value is None:
        return "verified" if category == "episodes" else "hypothesis"
    if not isinstance(value, str) or value not in STATUSES:
        raise ValueError(f"status must be one of: {', '.join(STATUSES)}")
    return value


def _normalize_scene_sigs(raw):
    if not isinstance(raw, list):
        return []
    sigs = []
    seen = set()
    for item in raw:
        if isinstance(item, str):
            val = item.strip()
            if val and val not in seen:
                seen.add(val)
                sigs.append(val)
    return sigs[-MAX_SCENE_SIGS:]


def _public_entry(entry):
    return {
        key: (list(value) if isinstance(value, list) else value)
        for key, value in entry.items()
        if key != "scene_sigs"
    }


def _storage_entry(entry):
    return {
        key: value
        for key, value in entry.items()
        if key != "category" and (key != "scene_sigs" or value)
    }


def _normalize_entry(raw, category):
    if not isinstance(raw, dict):
        raise ValueError(f"{category} entry must be an object")
    nid = raw.get("id")
    if not isinstance(nid, str) or not nid.strip():
        raise ValueError(f"{category} entry id must be a nonblank string")
    nid = nid.strip()
    text = _normalize_text(raw.get("text"), f"{category} entry text")
    raw_title = raw.get("title")
    if raw_title is None:
        title = _derive_title(text)
    elif isinstance(raw_title, str):
        title = clip_text(_strip_frame_refs(raw_title), TITLE_LIMIT) or _derive_title(text)
    else:
        raise ValueError(f"{category} entry title must be a string")
    tags = _normalize_tags(raw.get("tags"))
    status = _normalize_status(raw.get("status"), category)
    evidence_ids = _normalize_evidence_ids(raw.get("evidence_ids"))
    scene_sigs = _normalize_scene_sigs(raw.get("scene_sigs"))
    return {
        "id": nid,
        "category": category,
        "title": title,
        "text": text,
        "tags": tags,
        "status": status,
        "evidence_ids": evidence_ids,
        "scene_sigs": scene_sigs,
    }


def _entry_summary(entry):
    return {
        "id": entry["id"],
        "category": entry["category"],
        "title": entry["title"],
        "tags": list(entry["tags"]),
        "status": entry["status"],
        "snippet": clip_text(entry["text"], SNIPPET_LIMIT),
        "evidence_ids": list(entry["evidence_ids"]),
    }


def _normalize_goal(raw, next_goal_num, seen_ids):
    if not isinstance(raw, dict):
        raise ValueError("goal entry must be an object")
    raw_title = raw.get("title")
    if not isinstance(raw_title, str) or not raw_title.strip():
        raise ValueError("goal title must be a nonblank string")
    title = clip_text(_strip_frame_refs(raw_title), GOAL_TITLE_LIMIT)
    if not title:
        raise ValueError("goal title must be a nonblank string")
    raw_id = raw.get("id")
    if raw_id is None or (isinstance(raw_id, str) and not raw_id.strip()):
        while f"g{next_goal_num}" in seen_ids:
            next_goal_num += 1
        gid = f"g{next_goal_num}"
        next_goal_num += 1
    elif isinstance(raw_id, str):
        gid = raw_id.strip()
    else:
        raise ValueError("goal id must be a string")
    if gid in seen_ids:
        raise ValueError(f"duplicate goal id: {gid}")
    seen_ids.add(gid)

    raw_status = raw.get("status")
    if raw_status is None:
        status = "active"
    elif isinstance(raw_status, str) and raw_status in GOAL_STATUSES:
        status = raw_status
    else:
        raise ValueError(f"goal status must be one of: {', '.join(GOAL_STATUSES)}")

    parent_id = raw.get("parent_id")
    if parent_id is not None:
        if not isinstance(parent_id, str):
            raise ValueError("goal parent_id must be null or a string")
        parent_id = parent_id.strip() or None

    notes = raw.get("notes")
    if notes is None:
        notes_text = ""
    elif isinstance(notes, str):
        notes_text = clip_text(_strip_frame_refs(notes), GOAL_NOTES_LIMIT)
    else:
        raise ValueError("goal notes must be a string")

    goal = {"id": gid, "title": title, "status": status, "parent_id": parent_id}
    if notes_text:
        goal["notes"] = notes_text
    return goal, next_goal_num


class MemoryStore(ABC):
    """Backend-agnostic interface for structured agent memory and retrieval."""

    @abstractmethod
    def search(self, query="", category=None, tags=None, status=None, limit=5):
        """Return compact summaries matching the query and filters."""

    @abstractmethod
    def get(self, ids):
        """Fetch full entries by ID in requested order."""

    @abstractmethod
    def upsert(self, category, title, text, tags=None, status=None, evidence_ids=None, entry_id=None, scene_sigs=None):
        """Insert or update an entry and return metadata about the change."""

    @abstractmethod
    def delete(self, entry_id):
        """Delete an entry by ID if present."""

    @abstractmethod
    def update_goals(self, goals):
        """Replace the active hierarchical goal list."""

    @abstractmethod
    def pin_context(self, ids):
        """Pin up to MAX_PINNED existing entry IDs into active_context."""

    @abstractmethod
    def set_working(self, value):
        """Update the session-only working memory note."""

    @abstractmethod
    def recall_by_scene(
        self,
        scene_sig,
        limit=MAX_SCENE_RECALL,
        min_similarity=SCENE_RECALL_MIN_SIMILARITY,
        exclude_ids=(),
    ):
        """Recall relevant non-contradicted entries visually matching scene_sig."""

    @abstractmethod
    def fast_context(self):
        """Return compact, KV-cache-friendly memory context for fast decisions."""

    @abstractmethod
    def slow_context(self, scene_sig=None):
        """Return summary indices and active state for slow-loop reflection."""

    @abstractmethod
    def snapshot(self):
        """Return a serializable copy of all memory layers."""

    def validate_tool_call(self, call):
        if not isinstance(call, dict):
            raise ValueError("tool call must be an object")
        name = call.get("name")
        if not isinstance(name, str) or name not in MEMORY_TOOL_NAMES:
            raise ValueError(f"unknown memory tool: {name!r}")
        args = call.get("arguments")
        if args is None:
            flat_args = {key: value for key, value in call.items() if key not in ("name", "arguments")}
            if flat_args:
                args = flat_args
        elif isinstance(args, str):
            try:
                parsed_args = json.loads(args)
            except json.JSONDecodeError:
                parsed_args = None
            if isinstance(parsed_args, dict):
                args = parsed_args
        if not isinstance(args, dict):
            raise ValueError(f"{name} arguments must be an object")

        if name == "memory_search":
            query = args.get("query", "")
            if query is None:
                query = ""
            if not isinstance(query, str):
                raise ValueError("memory_search.query must be a string")
            category = args.get("category")
            if category is not None and category not in CATEGORIES:
                raise ValueError(f"memory_search.category must be one of: {', '.join(CATEGORIES)}")
            tags = _normalize_tags(args.get("tags"))
            status = args.get("status")
            if status is not None and status not in STATUSES:
                raise ValueError(f"memory_search.status must be one of: {', '.join(STATUSES)}")
            limit = args.get("limit", 5)
            if type(limit) is not int or limit < 1:
                raise ValueError("memory_search.limit must be a positive integer")
            return {
                "name": name,
                "arguments": {
                    "query": query,
                    "category": category,
                    "tags": tags,
                    "status": status,
                    "limit": min(limit, 10),
                },
            }

        if name == "memory_get":
            ids = args.get("ids")
            if not isinstance(ids, list) or any(not isinstance(item, str) or not item.strip() for item in ids):
                raise ValueError("memory_get.ids must be a list of nonblank strings")
            return {"name": name, "arguments": {"ids": [item.strip() for item in ids[:10]]}}

        if name == "memory_upsert":
            category = args.get("category")
            if category not in CATEGORIES:
                raise ValueError(f"memory_upsert.category must be one of: {', '.join(CATEGORIES)}")
            raw_text = args.get("text") if "text" in args else args.get("content")
            text = _normalize_text(raw_text, "memory_upsert.text")
            raw_title = args.get("title")
            if raw_title is None:
                title = _derive_title(text)
            elif isinstance(raw_title, str):
                title = clip_text(_strip_frame_refs(raw_title), TITLE_LIMIT) or _derive_title(text)
            else:
                raise ValueError("memory_upsert.title must be a string")
            tags = _normalize_tags(args.get("tags"))
            status = _normalize_status(args.get("status"), category)
            evidence_ids = _normalize_evidence_ids(args.get("evidence_ids"))
            raw_id = args.get("entry_id") if "entry_id" in args else args.get("id")
            if raw_id is not None:
                if not isinstance(raw_id, str) or not raw_id.strip():
                    raise ValueError("memory_upsert.id must be a nonblank string")
                entry_id = raw_id.strip()
            else:
                entry_id = None
            return {
                "name": name,
                "arguments": {
                    "category": category,
                    "title": title,
                    "text": text,
                    "tags": tags,
                    "status": status,
                    "evidence_ids": evidence_ids,
                    "entry_id": entry_id,
                },
            }

        if name == "memory_delete":
            raw_id = args.get("entry_id") if "entry_id" in args else args.get("id")
            if not isinstance(raw_id, str) or not raw_id.strip():
                raise ValueError("memory_delete.id must be a nonblank string")
            return {"name": name, "arguments": {"entry_id": raw_id.strip()}}

        if name == "goal_update":
            goals = args.get("goals")
            if not isinstance(goals, list):
                raise ValueError("goal_update.goals must be a list")
            seen_ids = set()
            next_num = 1
            validated_goals = []
            for raw_goal in goals[:MAX_GOALS]:
                goal, next_num = _normalize_goal(raw_goal, next_num, seen_ids)
                validated_goals.append(goal)
            return {"name": name, "arguments": {"goals": validated_goals}}

        if name == "pin_context":
            ids = args.get("ids")
            if not isinstance(ids, list) or any(not isinstance(item, str) or not item.strip() for item in ids):
                raise ValueError("pin_context.ids must be a list of nonblank strings")
            return {"name": name, "arguments": {"ids": [item.strip() for item in ids]}}

        raise ValueError(f"unknown memory tool: {name!r}")

    def validate_tool_calls(self, calls):
        if not isinstance(calls, list):
            raise ValueError("tool_calls must be a list")
        return [self.validate_tool_call(call) for call in calls[:MAX_TOOL_CALLS_PER_ROUND]]

    def execute_tool(self, name, arguments, scene_sigs=None):
        if name == "memory_search":
            return self.search(**arguments)
        if name == "memory_get":
            return self.get(**arguments)
        if name == "memory_upsert":
            return self.upsert(**arguments, scene_sigs=scene_sigs)
        if name == "memory_delete":
            return self.delete(**arguments)
        if name == "goal_update":
            return self.update_goals(**arguments)
        if name == "pin_context":
            return self.pin_context(**arguments)
        raise ValueError(f"unknown memory tool: {name!r}")


class JsonMemoryStore(MemoryStore):
    """Atomic JSON-backed MemoryStore with in-memory BM25/tag search and v2 migration."""

    def __init__(self, path, reset=False):
        self.path = Path(path)
        self.working = ""
        self.goals = []
        self.pinned_ids = []
        self.entries = {category: [] for category in CATEGORIES}
        self._next_id = {category: 1 for category in CATEGORIES}
        self._next_goal_id = 1
        self._sig_cache = {}
        if reset:
            self.save()
        elif self.path.exists():
            data = json.loads(self.path.read_text(encoding="utf-8"))
            if isinstance(data, dict) and set(data) == {"episodic", "semantic"}:
                self._load_legacy_v2(data)
                self.save()
            elif isinstance(data, dict) and data.get("version") == SCHEMA_VERSION:
                self._load_v3(data)
            else:
                raise ValueError(f"Invalid memory file format: {self.path}")

    def _refresh_next_ids(self):
        for category in CATEGORIES:
            prefix = PREFIXES[category]
            max_num = max(
                (
                    int(entry["id"][len(prefix):])
                    for entry in self.entries[category]
                    if entry["id"].startswith(prefix) and entry["id"][len(prefix):].isdigit()
                ),
                default=0,
            )
            self._next_id[category] = max_num + 1
        max_goal = max(
            (
                int(goal["id"][1:])
                for goal in self.goals
                if goal["id"].startswith("g") and goal["id"][1:].isdigit()
            ),
            default=0,
        )
        self._next_goal_id = max_goal + 1

    def _load_legacy_v2(self, data):
        seen_ep = set()
        for item in data["episodic"]:
            if not isinstance(item, dict) or set(item) != {"id", "text"}:
                raise ValueError(f"Persistent memory episodic note must have id and text")
            nid = item["id"]
            if not isinstance(nid, str) or not nid.strip() or nid in seen_ep:
                raise ValueError("Persistent memory episodic note id must be a unique nonblank string")
            seen_ep.add(nid)
            self.entries["episodes"].append(_normalize_entry(
                {"id": nid, "text": item["text"], "status": "verified"},
                "episodes",
            ))

        seen_sem = set()
        for idx, item in enumerate(data["semantic"], 1):
            if not isinstance(item, dict) or set(item) != {"id", "text"}:
                raise ValueError("Persistent memory semantic note must have id and text")
            nid = item["id"]
            if not isinstance(nid, str) or not nid.strip() or nid in seen_sem:
                raise ValueError("Persistent memory semantic note id must be a unique nonblank string")
            seen_sem.add(nid)
            entry = _normalize_entry(
                {"id": f"k{idx}", "text": item["text"], "status": "verified"},
                "knowledge",
            )
            self.entries["knowledge"].append(entry)
        self.pinned_ids = [entry["id"] for entry in self.entries["knowledge"][:MAX_PINNED]]
        self._refresh_next_ids()

    def _load_v3(self, data):
        for category in CATEGORIES:
            raw_list = data.get(category, [])
            if not isinstance(raw_list, list):
                raise ValueError(f"Persistent memory {category} must be a list")
            seen_ids = set()
            validated = []
            for item in raw_list:
                entry = _normalize_entry(item, category)
                if entry["id"] in seen_ids:
                    raise ValueError(f"Duplicate {category} entry id: {entry['id']}")
                seen_ids.add(entry["id"])
                validated.append(entry)
            self.entries[category] = validated[-MAX_ENTRIES_PER_CATEGORY:]

        raw_goals = data.get("goals", [])
        if not isinstance(raw_goals, list):
            raise ValueError("Persistent memory goals must be a list")
        all_ids = {
            entry["id"]
            for cat in CATEGORIES
            for entry in self.entries[cat]
        }
        for cat in CATEGORIES:
            for entry in self.entries[cat]:
                if entry["evidence_ids"]:
                    entry["evidence_ids"] = [
                        eid for eid in entry["evidence_ids"]
                        if eid in all_ids and eid != entry["id"]
                    ]
        seen_goal_ids = set()
        next_goal_num = 1
        validated_goals = []
        for raw_goal in raw_goals[:MAX_GOALS]:
            goal, next_goal_num = _normalize_goal(raw_goal, next_goal_num, seen_goal_ids)
            validated_goals.append(goal)
        self.goals = validated_goals

        raw_pinned = data.get("pinned_ids", [])
        if not isinstance(raw_pinned, list) or any(not isinstance(i, str) for i in raw_pinned):
            raise ValueError("Persistent memory pinned_ids must be a list of strings")
        valid_ids = {
            entry["id"]
            for cat in CATEGORIES
            for entry in self.entries[cat]
            if entry["status"] != "contradicted"
        }
        self.pinned_ids = [
            nid for nid in dict.fromkeys(i.strip() for i in raw_pinned if i.strip())
            if nid in valid_ids
        ][:MAX_PINNED]
        self._refresh_next_ids()

    def save(self):
        atomic_json(self.path, {
            "version": SCHEMA_VERSION,
            "goals": self.goals,
            "pinned_ids": self.pinned_ids,
            "knowledge": [_storage_entry(entry) for entry in self.entries["knowledge"]],
            "skills": [_storage_entry(entry) for entry in self.entries["skills"]],
            "episodes": [_storage_entry(entry) for entry in self.entries["episodes"]],
        })

    def _decode_sig(self, sig):
        if not isinstance(sig, str) or not sig:
            return None
        cached = self._sig_cache.get(sig)
        if cached is not None:
            return cached
        try:
            arr = decode_scene_signature(sig)
        except (ValueError, zlib.error, binascii.Error):
            return None
        self._sig_cache[sig] = arr
        return arr

    def _merge_scene_sigs(self, existing_sigs, new_sigs):
        merged = list(existing_sigs)
        for sig in new_sigs:
            arr = self._decode_sig(sig)
            if arr is None:
                continue
            duplicate = False
            for old_sig in merged:
                old_arr = self._decode_sig(old_sig)
                if old_arr is not None and scene_signature_similarity(old_arr, arr, max_dx=1) >= SCENE_SIG_DEDUP_SIMILARITY:
                    duplicate = True
                    break
            if not duplicate:
                merged.append(sig)
        return merged[-MAX_SCENE_SIGS:]

    def _entry_index(self):
        index = {}
        for category in CATEGORIES:
            for entry in self.entries[category]:
                index[entry["id"]] = entry
        return index

    def _prune_evidence_ids(self, removed_ids):
        if not removed_ids:
            return
        for category in CATEGORIES:
            for entry in self.entries[category]:
                if entry["evidence_ids"]:
                    entry["evidence_ids"] = [
                        eid for eid in entry["evidence_ids"] if eid not in removed_ids
                    ]

    def _pinned_entries(self):
        index = self._entry_index()
        return [index[nid] for nid in self.pinned_ids if nid in index]

    def search(self, query="", category=None, tags=None, status=None, limit=5):
        if category is not None and category not in CATEGORIES:
            raise ValueError(f"category must be one of: {', '.join(CATEGORIES)}")
        if status is not None and status not in STATUSES:
            raise ValueError(f"status must be one of: {', '.join(STATUSES)}")
        norm_tags = set(_normalize_tags(tags))
        limit = max(1, min(int(limit), 10))

        pool = []
        cats = (category,) if category is not None else CATEGORIES
        for cat in cats:
            for recency, entry in enumerate(self.entries[cat]):
                if status is not None and entry["status"] != status:
                    continue
                if norm_tags and not norm_tags.issubset(entry["tags"]):
                    continue
                pool.append((recency, entry))

        query_text = (query or "").strip()
        if not query_text:
            pool.sort(key=lambda item: item[0], reverse=True)
            return [_entry_summary(entry) for _, entry in pool[:limit]]

        query_lower = query_text.lower()
        q_tokens = _tokenize(query_text)
        if not q_tokens:
            matches = [
                (
                    (2.0 if query_lower in entry["title"].lower() else 0.0)
                    + (1.0 if query_lower in entry["text"].lower() else 0.0),
                    recency,
                    entry,
                )
                for recency, entry in pool
                if query_lower in entry["title"].lower() or query_lower in entry["text"].lower()
            ]
            matches.sort(key=lambda item: (item[0], item[1]), reverse=True)
            return [_entry_summary(entry) for _, _, entry in matches[:limit]]

        # Compute lightweight BM25 over title, tags, and text across the filtered pool.
        n_docs = len(pool)
        if n_docs == 0:
            return []
        doc_tokens = []
        df = Counter()
        for recency, entry in pool:
            t_tokens = _tokenize(entry["title"])
            g_tokens = _tokenize(" ".join(entry["tags"]))
            b_tokens = _tokenize(entry["text"])
            combined_unique = set(t_tokens) | set(g_tokens) | set(b_tokens)
            for tok in combined_unique:
                df[tok] += 1
            doc_tokens.append((recency, entry, Counter(t_tokens), Counter(g_tokens), Counter(b_tokens)))

        avg_len = sum(len(e["text"]) + len(e["title"]) for _, e, _, _, _ in doc_tokens) / max(n_docs, 1)
        k1 = 1.2
        b = 0.75
        scored = []
        for recency, entry, tf_title, tf_tags, tf_body in doc_tokens:
            doc_len = len(entry["text"]) + len(entry["title"])
            norm = 1.0 - b + b * (doc_len / max(avg_len, 1.0))
            score = 0.0
            for tok in q_tokens:
                idf = math.log(1.0 + (n_docs - df[tok] + 0.5) / (df[tok] + 0.5))
                tf = 2.5 * tf_title[tok] + 2.0 * tf_tags[tok] + tf_body[tok]
                if tf > 0:
                    score += idf * ((tf * (k1 + 1.0)) / (tf + k1 * norm))
            if query_lower in entry["title"].lower():
                score += 1.5
            elif query_lower in entry["text"].lower():
                score += 0.5
            if score > 0:
                scored.append((score, recency, entry))

        scored.sort(key=lambda item: (item[0], item[1]), reverse=True)
        return [_entry_summary(entry) for _, _, entry in scored[:limit]]

    def get(self, ids):
        index = self._entry_index()
        found = []
        missing = []
        for nid in ids:
            if nid in index:
                found.append(_public_entry(index[nid]))
            else:
                missing.append(nid)
        return {"entries": found, "missing": missing}

    def upsert(self, category, title, text, tags=None, status=None, evidence_ids=None, entry_id=None, scene_sigs=None):
        if category not in CATEGORIES:
            raise ValueError(f"category must be one of: {', '.join(CATEGORIES)}")
        norm_text = _normalize_text(text, "text")
        clean_title = _strip_frame_refs(title or "")
        explicit_title = bool(clean_title)
        norm_title = clip_text(clean_title, TITLE_LIMIT) or _derive_title(norm_text)
        norm_tags = _normalize_tags(tags)
        norm_status = _normalize_status(status, category)
        raw_evidence = _normalize_evidence_ids(evidence_ids)
        incoming_sigs = _normalize_scene_sigs(scene_sigs)

        cat_list = self.entries[category]
        target = None
        if entry_id is not None:
            for item in cat_list:
                if item["id"] == entry_id:
                    target = item
                    break
        if target is None:
            for item in cat_list:
                if item["text"] == norm_text:
                    target = item
                    break
        if target is None and explicit_title and category in ("knowledge", "skills"):
            title_key = _normalize_title_key(norm_title)
            for item in reversed(cat_list):
                if _normalize_title_key(item["title"]) == title_key:
                    target = item
                    break

        valid_ids = self._entry_index()
        self_id = target["id"] if target is not None else None
        norm_evidence = [
            eid for eid in raw_evidence
            if eid in valid_ids and eid != self_id
        ]

        if target is not None:
            target["title"] = norm_title
            target["text"] = norm_text
            target["tags"] = norm_tags or target["tags"]
            target["status"] = norm_status
            existing_ev = [
                eid for eid in target["evidence_ids"]
                if eid in valid_ids and eid != target["id"]
            ]
            if norm_evidence:
                merged_ev = list(dict.fromkeys([*existing_ev, *norm_evidence]))
                target["evidence_ids"] = merged_ev[:MAX_EVIDENCE_IDS]
            else:
                target["evidence_ids"] = existing_ev
            if incoming_sigs:
                existing_sigs = target.get("scene_sigs", [])
                if not existing_sigs:
                    target["scene_sigs"] = self._merge_scene_sigs([], incoming_sigs)
                else:
                    # Only attach current-location signatures when visually near this entry's saved spot.
                    same_spot = any(
                        scene_signature_similarity(old_arr, new_arr) >= SCENE_SIG_ATTACH_SIMILARITY
                        for old_sig in existing_sigs
                        if (old_arr := self._decode_sig(old_sig)) is not None
                        for new_sig in incoming_sigs
                        if (new_arr := self._decode_sig(new_sig)) is not None
                    )
                    if same_spot:
                        target["scene_sigs"] = self._merge_scene_sigs(existing_sigs, incoming_sigs)
            cat_list.remove(target)
            cat_list.append(target)
            action = "updated"
            entry = target
        else:
            prefix = PREFIXES[category]
            nid = f"{prefix}{self._next_id[category]}"
            self._next_id[category] += 1
            entry = {
                "id": nid,
                "category": category,
                "title": norm_title,
                "text": norm_text,
                "tags": norm_tags,
                "status": norm_status,
                "evidence_ids": norm_evidence,
                "scene_sigs": self._merge_scene_sigs([], incoming_sigs),
            }
            cat_list.append(entry)
            if len(cat_list) > MAX_ENTRIES_PER_CATEGORY:
                evicted = cat_list[:-MAX_ENTRIES_PER_CATEGORY]
                evicted_ids = {item["id"] for item in evicted}
                self.entries[category] = cat_list[-MAX_ENTRIES_PER_CATEGORY:]
                self.pinned_ids = [pid for pid in self.pinned_ids if pid not in evicted_ids]
                self._prune_evidence_ids(evicted_ids)
            action = "added"

        eid = entry["id"]
        if entry["status"] == "contradicted":
            if eid in self.pinned_ids:
                self.pinned_ids.remove(eid)
        elif category in ("knowledge", "skills"):
            if eid in self.pinned_ids:
                self.pinned_ids.remove(eid)
                self.pinned_ids.append(eid)
            elif len(self.pinned_ids) < MAX_PINNED:
                self.pinned_ids.append(eid)
            elif entry["status"] == "verified":
                index = self._entry_index()
                evict_idx = next(
                    (
                        idx
                        for idx, pid in enumerate(self.pinned_ids)
                        if index.get(pid, {}).get("status") != "verified"
                    ),
                    0,
                )
                self.pinned_ids.pop(evict_idx)
                self.pinned_ids.append(eid)

        self.save()
        return {"id": entry["id"], "action": action, "entry": _public_entry(entry)}

    def delete(self, entry_id):
        deleted = False
        for category in CATEGORIES:
            before_len = len(self.entries[category])
            self.entries[category] = [e for e in self.entries[category] if e["id"] != entry_id]
            if len(self.entries[category]) < before_len:
                deleted = True
        if entry_id in self.pinned_ids:
            self.pinned_ids = [pid for pid in self.pinned_ids if pid != entry_id]
        if deleted:
            self._prune_evidence_ids({entry_id})
            self.save()
        return {"id": entry_id, "deleted": deleted}

    def update_goals(self, goals):
        if not isinstance(goals, list):
            raise ValueError("goals must be a list")
        seen_ids = set()
        validated = []
        for raw_goal in goals[:MAX_GOALS]:
            goal, self._next_goal_id = _normalize_goal(raw_goal, self._next_goal_id, seen_ids)
            validated.append(goal)
        self.goals = validated
        self.save()
        return {"goals": [goal.copy() for goal in self.goals]}

    def pin_context(self, ids):
        if not isinstance(ids, list):
            raise ValueError("ids must be a list of strings")
        valid_ids = self._entry_index()
        pinned = []
        ignored = []
        for raw in ids:
            if not isinstance(raw, str) or not raw.strip():
                raise ValueError("pin_context ids must be nonblank strings")
            nid = raw.strip()
            if nid in valid_ids:
                if nid not in pinned and len(pinned) < MAX_PINNED:
                    pinned.append(nid)
            else:
                ignored.append(nid)
        self.pinned_ids = pinned
        self.save()
        return {"pinned_ids": list(self.pinned_ids), "ignored": ignored}

    def set_working(self, value):
        if value is not None:
            self.working = working_value(value)
        return self.working

    def recall_by_scene(
        self,
        scene_sig,
        limit=MAX_SCENE_RECALL,
        min_similarity=SCENE_RECALL_MIN_SIMILARITY,
        exclude_ids=(),
    ):
        query_arr = self._decode_sig(scene_sig)
        if query_arr is None or limit <= 0:
            return []
        exclude = set(exclude_ids or ())
        matches = []
        for category in CATEGORIES:
            cat_bonus = 0.03 if category == "skills" else (0.015 if category == "knowledge" else 0.0)
            for recency, entry in enumerate(self.entries[category]):
                if entry["id"] in exclude or entry["status"] == "contradicted":
                    continue
                sigs = entry.get("scene_sigs")
                if not sigs:
                    continue
                sims = [
                    scene_signature_similarity(query_arr, sig_arr)
                    for sig in sigs
                    if (sig_arr := self._decode_sig(sig)) is not None
                ]
                if not sims:
                    continue
                sim = max(sims)
                if sim < min_similarity:
                    continue
                status_bonus = 0.01 if entry["status"] == "verified" else 0.0
                matches.append((sim + cat_bonus + status_bonus, recency, sim, entry))
        matches.sort(key=lambda item: (item[0], item[1]), reverse=True)
        return [
            {
                "id": entry["id"],
                "category": entry["category"],
                "title": entry["title"],
                "text": entry["text"],
                "similarity": round(sim, 3),
            }
            for _, _, sim, entry in matches[:limit]
        ]

    def fast_context(self):
        return {
            "goals": [goal.copy() for goal in self.goals if goal["status"] != "completed"],
            "active_context": [
                {
                    "id": entry["id"],
                    "category": entry["category"],
                    "title": entry["title"],
                    "text": entry["text"],
                }
                for entry in self._pinned_entries()
            ],
            "working": self.working,
        }

    def slow_context(self, scene_sig=None):
        scene_matches = []
        if scene_sig:
            index = self._entry_index()
            for item in self.recall_by_scene(scene_sig, limit=MAX_SLOW_SCENE_MATCHES):
                entry = index.get(item["id"])
                if entry is not None:
                    scene_matches.append({
                        "id": item["id"],
                        "category": item["category"],
                        "title": item["title"],
                        "status": entry["status"],
                        "similarity": item["similarity"],
                    })
        return {
            "counts": {category: len(self.entries[category]) for category in CATEGORIES},
            "unresolved_count": sum(
                1
                for category in CATEGORIES
                for entry in self.entries[category]
                if "unresolved" in entry["tags"]
            ),
            "goals": [goal.copy() for goal in self.goals],
            "pinned_ids": list(self.pinned_ids),
            "active_context": [_public_entry(entry) for entry in self._pinned_entries()],
            "scene_matches": scene_matches,
            "recent_index": {
                "knowledge": [_entry_summary(e) for e in self.entries["knowledge"][-8:]],
                "skills": [_entry_summary(e) for e in self.entries["skills"][-8:]],
                "episodes": [_entry_summary(e) for e in self.entries["episodes"][-6:]],
            },
            "working": self.working,
        }

    def snapshot(self):
        return {
            "version": SCHEMA_VERSION,
            "working": self.working,
            "goals": [goal.copy() for goal in self.goals],
            "pinned_ids": list(self.pinned_ids),
            "knowledge": [_public_entry(entry) for entry in self.entries["knowledge"]],
            "skills": [_public_entry(entry) for entry in self.entries["skills"]],
            "episodes": [_public_entry(entry) for entry in self.entries["episodes"]],
        }


Memory = JsonMemoryStore
