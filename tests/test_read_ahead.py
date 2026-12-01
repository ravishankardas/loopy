"""Reading the user's words ahead while they talk (app._ReadAhead, Brain.read_ahead)."""
import os
import tempfile
import threading
import time
import unittest
from pathlib import Path

os.environ.setdefault("LOOPY_LOG_FILE", "")

from loopy.app import _ReadAhead  # noqa: E402
from loopy.brain import Brain  # noqa: E402


class FakeBrain:
    def __init__(self):
        self.read: list[str] = []
        self.hold = threading.Event()
        self.hold.set()

    def read_ahead(self, text: str) -> None:
        self.hold.wait(5)
        self.read.append(text)


def wait_for(brain: FakeBrain, count: int) -> None:
    deadline = time.monotonic() + 5
    while len(brain.read) < count and time.monotonic() < deadline:
        time.sleep(0.01)


class ReadAhead(unittest.TestCase):
    def test_words_go_to_the_brain_while_the_user_talks(self):
        brain = FakeBrain()
        ahead = _ReadAhead(brain)  # type: ignore[arg-type]
        ahead.start()
        ahead.offer("What time")
        wait_for(brain, 1)
        self.assertEqual(brain.read, ["What time"])

    def test_nothing_is_read_outside_an_utterance(self):
        # Words arriving after the user finished (a late pause pass) would undo the reply's cache.
        brain = FakeBrain()
        ahead = _ReadAhead(brain)  # type: ignore[arg-type]
        ahead.offer("before")
        ahead.start()
        ahead.stop()
        ahead.offer("after")
        time.sleep(0.2)
        self.assertEqual(brain.read, [])

    def test_only_the_newest_words_are_read(self):
        brain = FakeBrain()
        ahead = _ReadAhead(brain)  # type: ignore[arg-type]
        ahead.start()
        brain.hold.clear()          # the brain is busy reading the first words
        ahead.offer("What")
        time.sleep(0.1)
        ahead.offer("What time")
        ahead.offer("What time is it")
        brain.hold.set()
        wait_for(brain, 2)
        time.sleep(0.1)
        self.assertEqual(brain.read, ["What", "What time is it"])

    def test_the_name_is_taken_off_like_the_reply_does(self):
        brain = FakeBrain()
        ahead = _ReadAhead(brain)  # type: ignore[arg-type]
        ahead.start()
        ahead.offer("Hey Loopy, what time is it")
        wait_for(brain, 1)
        self.assertEqual(brain.read, ["what time is it"])

    def test_read_ahead_does_nothing_before_the_model_is_loaded(self):
        brain = Brain(Path(tempfile.gettempdir()) / "no-model.gguf")
        brain.read_ahead("hello")   # no model yet: no error, no change
        self.assertEqual(brain._history, [])


if __name__ == "__main__":
    unittest.main()
