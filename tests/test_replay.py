import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from ancestor.replay import public_records, schedule


class TestReplay(unittest.TestCase):
    def test_source_coverage_and_determinism(self):
        works = [dict(source_id=f"WORK-{i:03d}:WIN-0", kind="continuation") for i in range(1, 12)]
        core = [dict(source_id="CONSTITUTION:01")]
        def make(books):
            sets = [[dict(source_id=f"{name}:{i}") for i in range(20)]
                    for name in ("MBPP", "GSM8K", "SQUAD")]
            return schedule(books, core, sets, 1729, 48)
        rows = make(works)
        self.assertEqual(rows, make(works))
        self.assertEqual(len(rows), 48)
        for row in works + core:
            self.assertEqual(rows.count(row), 1)
        for i in range(0, 48, 4):
            ids = [r["source_id"].split(":")[0] for r in rows[i:i + 4]]
            self.assertTrue({"MBPP", "GSM8K", "SQUAD"} <= set(ids))
        with self.assertRaises(ValueError):
            make(works[1:])

    def test_training_examples_are_parsed_without_execution(self):
        code = [{"task_id": 520, "text": "Compute a cube", "code": "def cube(x): return x ** 3"},
                {"task_id": 521, "text": "Fibonacci computation", "code": "def fib(n): pass"},
                {"task_id": 522, "text": "Invalid", "code": "def invalid("},
                {"task_id": 523, "text": "Skip top level", "code": "raise Exception()"}]
        question = {"id": "abc", "question": "Where did she go?",
                    "answers": [{"answer_start": 13, "text": "Rome"}]}
        data = {"mbpp": "\n".join(map(json.dumps, code)),
                "gsm8k": json.dumps({"question": "Double 800?", "answer": "work #### 1,600"}),
                "squad": json.dumps({"data": [{"paragraphs": [
                    {"context": "Ana moved to Rome.", "qas": [question]}]}]})}
        with tempfile.TemporaryDirectory() as tmp, patch("ancestor.replay.read_source",
                side_effect=lambda name, folder: data[name]):
            python, math, reading = public_records(Path(tmp))
        self.assertEqual([r["source_id"] for r in python], ["MBPP:520"])
        self.assertEqual(math[0]["response"], "1600")
        self.assertEqual(reading[0]["response"], "Rome")
