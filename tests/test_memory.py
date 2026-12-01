"""Loopy's memory of past conversations (memory.py, and the brain saving it)."""
import os
import tempfile
import unittest
from datetime import date
from pathlib import Path

os.environ.setdefault("LOOPY_LOG_FILE", "")

from fakes import FakeLlama  # noqa: E402
from loopy.brain import Brain  # noqa: E402
from loopy.memory import MAX_FACTS, MAX_RECENT, Memory  # noqa: E402

DEC_1 = date(2026, 12, 1)


class Tags(unittest.TestCase):
    def test_remember_update_and_forget(self):
        memory = Memory(facts=["Name is Ravi", "Lives in Bangalore", "Likes philosophy"])
        changes = memory.apply("[none] Big move! [remember 2: Lives in Hyderabad] [forget 3] "
                               "[remember: Likes physics]")
        self.assertEqual(memory.facts, ["Name is Ravi", "Lives in Hyderabad", "Likes physics"])
        self.assertEqual(len(changes), 3)

    def test_numbers_mean_the_list_shown_this_conversation(self):
        # Facts saved earlier in the conversation don't shift the numbers the model sees.
        memory = Memory(facts=["A", "B"])
        memory.apply("[remember: C]")
        memory.apply("[forget 1] [remember 2: B2]")
        self.assertEqual(memory.facts, ["B2", "C"])
        self.assertIn("1. A", memory.note() or "")   # the prompt keeps showing the start's list
        memory.begin_conversation()
        self.assertIn("1. B2", memory.note() or "")

    def test_bad_tags_are_ignored(self):
        memory = Memory(facts=["Name is Ravi"])
        memory.apply("[remember 7: nonsense] [forget 0] [remember: ] [remember: name is ravi]")
        self.assertEqual(memory.facts, ["Name is Ravi", "nonsense"])   # unknown number: just a new fact
        memory.apply("[forget 9]")
        self.assertEqual(len(memory.facts), 2)

    def test_sizes_stay_bounded(self):
        memory = Memory()
        for i in range(MAX_FACTS + 3):
            memory.apply(f"[remember: fact {i}]")
            memory.add_summary(f"chat {i}", DEC_1)
        self.assertEqual(len(memory.facts), MAX_FACTS)
        self.assertEqual(memory.facts[-1], f"fact {MAX_FACTS + 2}")   # the oldest went
        self.assertEqual(len(memory.recent), MAX_RECENT)

    def test_long_lines_are_cut(self):
        memory = Memory()
        memory.apply(f"[remember: {'x' * 500}]")
        self.assertLessEqual(len(memory.facts[0]), 120)

    def test_summary_is_one_clean_dated_line(self):
        memory = Memory()
        memory.add_summary('[none] "Talked about pollution and photosynthesis."\nExtra line', DEC_1)
        self.assertEqual(memory.recent, ["Dec 1: Talked about pollution and photosynthesis"])


class OnDisk(unittest.TestCase):
    def test_saved_and_loaded(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "memory.json"
            Memory(path, facts=["Name is Ravi"], recent=["Dec 1: hello"]).save()
            loaded = Memory.load(path)
            self.assertEqual((loaded.facts, loaded.recent), (["Name is Ravi"], ["Dec 1: hello"]))
            self.assertIn("1. Name is Ravi", loaded.note() or "")
            loaded.forget()
            self.assertTrue(Memory.load(path).empty)

    def test_a_broken_file_means_an_empty_memory(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "memory.json"
            path.write_text("{not json", encoding="utf-8")
            self.assertTrue(Memory.load(path).empty)


class InTheBrain(unittest.TestCase):
    def brain(self, memory: Memory, *replies: str) -> Brain:
        brain = Brain(Path("unused.gguf"), memory=memory)
        brain._llm = FakeLlama(*replies)  # type: ignore[assignment]
        return brain

    def test_the_memory_is_in_the_prompt_after_the_examples(self):
        brain = self.brain(Memory(facts=["Name is Ravi"]))
        messages = brain._messages([{"role": "user", "content": "hi"}])
        warmup = brain._warmup_messages()
        self.assertIn("Name is Ravi", messages[-2]["content"])
        self.assertEqual(messages[:-2], warmup[:-1])   # the saved warm-up's part is untouched
        self.assertNotIn("Name is Ravi", str(warmup))

    def test_no_memory_no_note(self):
        brain = self.brain(Memory())
        self.assertEqual(len(brain._messages([])), len(brain._warmup_messages()) - 1)

    def test_a_fact_is_saved_the_moment_it_is_said_and_never_spoken(self):
        memory = Memory()
        brain = self.brain(memory, "[none] Night shifts, oof! [remember: Works as a nurse]")
        heard: list[str] = []
        turn = brain.respond("I'm a nurse", on_text=heard.append)
        self.assertEqual(memory.facts, ["Works as a nurse"])
        self.assertEqual(turn.reply, "Night shifts, oof!")
        self.assertNotIn("remember", "".join(heard))
        self.assertIn("[remember: Works as a nurse]", brain._history[-1]["content"])  # it knows it's saved

    def test_the_prompt_stays_the_same_all_conversation(self):
        # Changing the memory mid-conversation would make the model re-read everything after it.
        memory = Memory(facts=["Name is Ravi"])
        brain = self.brain(memory, "[none] Oh nice! [remember: Likes physics]", "[none] Sure.")
        before = brain._messages([])
        brain.respond("I like physics", on_text=lambda _p: None)
        self.assertEqual(brain._messages([]), before)

    def test_a_finished_conversation_gets_a_summary_line(self):
        memory = Memory()
        brain = self.brain(memory, "[none] Nice to meet you, Ravi! [remember: Name is Ravi]",
                           "Ravi introduced himself", "x")
        brain.respond("I'm Ravi", on_text=lambda _p: None)
        brain.end_conversation()
        self.assertEqual(memory.facts, ["Name is Ravi"])
        self.assertEqual(len(memory.recent), 1)
        self.assertTrue(memory.recent[0].endswith("Ravi introduced himself"))
        self.assertIn("The conversation is over", brain._llm.calls[1][-1]["content"])  # type: ignore[union-attr]
        self.assertEqual(brain._history, [])
        self.assertEqual(memory.unsaved, [])
        self.assertIn("1. Name is Ravi", brain._messages([])[-1]["content"])   # the next conversation shows it

    def test_nothing_said_nothing_to_remember(self):
        memory = Memory()
        brain = self.brain(memory)
        self.assertEqual(brain.end_conversation(), [])
        self.assertEqual(brain._llm.calls, [])  # type: ignore[union-attr]

    def test_quitting_mid_conversation_keeps_it_for_next_time(self):
        memory = Memory()
        brain = self.brain(memory, "[none] Hello!")
        brain.respond("I'm Ravi", on_text=lambda _p: None)
        brain.save_unsaved()
        self.assertTrue(any("I'm Ravi" in m["content"] for m in memory.unsaved))

        later = self.brain(memory, "Ravi said hello", "x")
        later.remember_unsaved()
        self.assertEqual(len(memory.recent), 1)
        self.assertEqual(memory.unsaved, [])


if __name__ == "__main__":
    unittest.main()
