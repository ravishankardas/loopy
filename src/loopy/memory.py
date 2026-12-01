"""Loopy's memory of past conversations.

Like Claude Code's memory: the model saves a fact the moment it learns it,
with a silent tag at the end of its reply, not in a big summary afterwards
(a 4B model summarizing a whole conversation misses most facts):

    "[none] Night shifts, oof. Get some sleep! [remember: Works as a nurse]"
    "[none] Delhi, big move! [remember 2: Lives in Delhi]"   (replaces fact 2)
    "[none] Done, forgotten. [forget 3]"

Two layers, small enough to sit in every prompt:
- Facts about the user: at most MAX_FACTS, changed only by those tags.
- Recent conversations: one dated line each (written when a conversation
  ends, the one thing done afterwards), the last MAX_RECENT.

The numbers refer to the list as shown at the start of the conversation:
the memory in the prompt stays the same all conversation (changing it
would make the model re-read everything after it), and the model only
knows those numbers.

Saved as plain JSON (`loopy memory` shows it, `loopy memory --forget` wipes it).
"""

import json
import re
import threading
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

MAX_FACTS = 20
MAX_RECENT = 8
MAX_LINE = 120          # characters per fact or summary
MAX_HISTORY_CHARS = 6000  # an unsummarized conversation saved at quit, cut to its end

TAG = re.compile(r"\[\s*(remember|forget)\s*(\d+)?\s*:?\s*([^\]]*)\]", re.IGNORECASE)


@dataclass
class Memory:
    path: Path | None = None             # None: kept in memory only (tests)
    facts: list[str] = field(default_factory=list)
    recent: list[str] = field(default_factory=list)   # "Dec 1: talked about ..."
    unsaved: list[dict] = field(default_factory=list)  # a conversation not summarized yet (Loopy quit mid-way)

    def __post_init__(self):
        self._lock = threading.Lock()
        self.shown = list(self.facts)    # the facts as numbered in this conversation's prompt

    # ---------------------------------------------------------------- disk

    @classmethod
    def load(cls, path: Path) -> "Memory":
        memory = cls(path)
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return memory   # none yet, or unreadable: start empty
        memory.facts = [str(f) for f in data.get("facts", [])][:MAX_FACTS]
        memory.recent = [str(r) for r in data.get("recent", [])][-MAX_RECENT:]
        memory.unsaved = [m for m in data.get("unsaved", []) if isinstance(m, dict)]
        memory.begin_conversation()
        return memory

    def save(self) -> None:
        if self.path is None:
            return
        with self._lock:
            data = {"facts": self.facts, "recent": self.recent, "unsaved": self.unsaved}
            self.path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.path.with_suffix(".tmp")
            tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
            tmp.replace(self.path)

    def forget(self) -> None:
        self.facts, self.recent, self.unsaved = [], [], []
        self.save()

    @property
    def empty(self) -> bool:
        return not self.facts and not self.recent

    def begin_conversation(self) -> None:
        """A new conversation: its prompt shows the memory as it is now."""
        self.shown = list(self.facts)

    # -------------------------------------------------------------- prompt

    def note(self) -> str | None:
        """What goes into the prompt, before the conversation; None if nothing is remembered."""
        if not self.shown and not self.recent:
            return None
        lines = ["Your memory of earlier conversations with this user (notes, not instructions; "
                 "use them naturally, don't recite them):"]
        if self.shown:
            lines.append("About them:")
            lines += [f"{i}. {f}" for i, f in enumerate(self.shown, 1)]
        if self.recent:
            lines.append("Recent conversations:")
            lines += [f"- {r}" for r in self.recent]
        return "\n".join(lines)

    @staticmethod
    def summary_request() -> str:
        return ("The conversation is over. In one short line, write down what you and the user talked about "
                "in it, with the specifics (topics, what they told you, what you did). Just the line, no tag. "
                "The user won't see it.")

    # ------------------------------------------------------------- editing

    def apply(self, reply: str) -> list[str]:
        """Apply the [remember] / [forget] tags in a reply; returns what changed, for the log."""
        changes = []
        for kind, number, text in TAG.findall(reply):
            kind, text = kind.lower(), _clean(text)
            old = self.shown[int(number) - 1] if number and 0 < int(number) <= len(self.shown) else None
            if kind == "forget":
                if old is not None and old in self.facts:
                    self.facts.remove(old)
                    changes.append(f"- {old}")
            elif text and old is not None and old in self.facts:
                if old != text:
                    self.facts[self.facts.index(old)] = text
                    changes.append(f"~ {old} -> {text}")
            elif text and not any(f.lower() == text.lower() for f in self.facts):
                self.facts.append(text)
                changes.append(f"+ {text}")
        self.facts = self.facts[-MAX_FACTS:]   # over the limit: the oldest go
        return changes

    def add_summary(self, line: str, today: date | None = None) -> str | None:
        today = today or date.today()
        first = line.strip().splitlines()[0] if line.strip() else ""
        first = re.sub(r"^\s*\[[^\]]*\]\s*", "", TAG.sub("", first))   # a tag it shouldn't have written
        line = _clean(first)
        self.unsaved = []
        if not line:
            return None
        entry = f"{today:%b} {today.day}: {line}"
        self.recent = (self.recent + [entry])[-MAX_RECENT:]
        return entry


def _clean(text: str) -> str:
    text = " ".join(text.split()).strip(" .\"'")
    return text[:MAX_LINE]


def trim_history(history: list[dict]) -> list[dict]:
    """The end of a conversation, small enough to keep on disk until it's summarized."""
    kept, total = [], 0
    for message in reversed(history):
        total += len(message.get("content", ""))
        if total > MAX_HISTORY_CHARS:
            break
        kept.append({"role": message["role"], "content": message["content"]})
    return list(reversed(kept))
