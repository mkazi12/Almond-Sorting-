"""Per-session viewing preferences (SCRUM-102).

A viewing preference is the confidence threshold and the hidden classes.
Each session's preferences are one small JSON file named after its session
ID, kept apart from results files so saving them never changes a saved
detection and one session never overwrites another.
"""

import json
import os
import re
from dataclasses import dataclass
from pathlib import Path

# Session IDs are read from results files and become file names here, so
# only plain IDs are allowed: no "/" or "." that could point elsewhere.
_SAFE_SESSION_ID = re.compile(r"[A-Za-z0-9_-]{1,128}")


@dataclass(frozen=True)
class ViewPreferences:
    threshold: float
    hidden_class_ids: frozenset[int] = frozenset()


class ViewPreferenceStore:
    """One ``<session_id>.json`` file per session in ``folder``."""

    def __init__(self, folder: str | Path):
        self.folder = Path(folder)

    def path_for(self, session_id: str) -> Path:
        if not _SAFE_SESSION_ID.fullmatch(session_id):
            raise ValueError(f"session ID {session_id!r} cannot be used as a file name")
        return self.folder / f"{session_id}.json"

    def load(self, session_id: str) -> ViewPreferences | None:
        """The session's saved preferences, or None when it has none.

        Raises ValueError for a file that is not a preferences file.
        """
        path = self.path_for(session_id)
        if not path.exists():
            return None
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            return ViewPreferences(
                float(data["threshold"]),
                frozenset(int(class_id) for class_id in data["hidden_class_ids"]),
            )
        except (KeyError, TypeError) as error:
            raise ValueError(f"{path.name} is not a viewing preferences file") from error

    def save(self, session_id: str, preferences: ViewPreferences) -> None:
        path = self.path_for(session_id)
        self.folder.mkdir(parents=True, exist_ok=True)
        data = {
            "threshold": preferences.threshold,
            "hidden_class_ids": sorted(preferences.hidden_class_ids),
        }
        # Write a temporary file, then swap it in, so a crash mid-write
        # never leaves a half-written file behind.
        temporary = path.with_suffix(".tmp")
        temporary.write_text(json.dumps(data), encoding="utf-8")
        os.replace(temporary, path)
