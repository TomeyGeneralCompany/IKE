"""Unit tests for ancestor.worker_pool (no torch required)."""
from __future__ import annotations

import json
from pathlib import Path
import tempfile
import time
import unittest

from ancestor.worker_pool import (
    EventLog,
    RecursionGuardError,
    SharedBrief,
    Subtask,
    WorkerBudget,
    WorkerPool,
    default_decompose,
    format_event,
)


class WorkerPoolTests(unittest.TestCase):
    def test_decompose_chapter_goal_and_planner_json(self) -> None:
        brief = SharedBrief(goal="Write a 4 chapter book on local AI")
        tasks = default_decompose(brief.goal, brief, max_subtasks=8)
        self.assertEqual(len(tasks), 4)
        self.assertEqual([t.title for t in tasks], ["Chapter 1", "Chapter 2", "Chapter 3", "Chapter 4"])

        def planner(_prompt: str) -> str:
            return json.dumps([
                {"title": "Hook", "instructions": "Open with the problem."},
                {"title": "Design", "instructions": "Explain the controller gate."},
            ])

        planned = default_decompose("ignored", brief, max_subtasks=8, planner_fn=planner)
        self.assertEqual([t.title for t in planned], ["Hook", "Design"])

    def test_recursion_guard_blocks_nested_clones(self) -> None:
        pool = WorkerPool(lambda prompt, **_: prompt, budget=WorkerBudget(max_depth=1))
        bad = [Subtask("nested", 0, "Illegal", "Try to spawn deeper", depth=2)]
        with self.assertRaises(RecursionGuardError):
            pool.run_goal("test", subtasks=bad)

    def test_verify_gate_retries_and_passes(self) -> None:
        seen_prompts: list[str] = []

        def runner(prompt: str, **_: object) -> str:
            seen_prompts.append(prompt)
            return "TODO draft" if len(seen_prompts) == 1 else "Clean verified section."

        pool = WorkerPool(runner, budget=WorkerBudget(max_workers=1, per_worker_passes=2))
        report = pool.run_goal("Write 1 section on guards")
        self.assertEqual(len(report.missing_task_ids), 0)
        self.assertEqual(report.results[0].attempts, 2)
        self.assertIn("contains_placeholder", seen_prompts[1])
        self.assertIn("Clean verified section.", report.assembled)

    def test_out_of_order_workers_assemble_in_index_order_with_shared_brief(self) -> None:
        brief = SharedBrief(
            goal="Write a 3 chapter book",
            tone="Direct and grounded",
            facts=("Keep total budget under 512 tokens.",),
            constraints=("No placeholders.",),
        )
        prompts: list[str] = []

        def runner(prompt: str, *, subtask: Subtask, **_: object) -> str:
            prompts.append(prompt)
            time.sleep((2 - subtask.index) * 0.02)
            return f"Body for {subtask.title}"

        with tempfile.TemporaryDirectory() as tmp:
            log_path = Path(tmp) / "events.jsonl"
            log = EventLog(jsonl_path=log_path)
            pool = WorkerPool(runner, budget=WorkerBudget(max_workers=3), event_log=log)
            report = pool.run_goal(brief.goal, brief=brief)

            self.assertEqual(report.missing_task_ids, [])
            self.assertEqual([r.index for r in report.results], [0, 1, 2])
            self.assertLess(
                report.assembled.index("## Chapter 1"),
                report.assembled.index("## Chapter 2"),
            )
            self.assertLess(
                report.assembled.index("## Chapter 2"),
                report.assembled.index("## Chapter 3"),
            )
            for p in prompts:
                self.assertIn("Direct and grounded", p)
                self.assertIn("Keep total budget under 512 tokens.", p)

            lines = [json.loads(ln) for ln in log_path.read_text(encoding="utf-8").splitlines()]
            kinds = {e["kind"] for e in lines}
            self.assertTrue({"plan_created", "worker_spawned", "worker_passed", "merge_completed"} <= kinds)
            self.assertTrue(all(format_event(e) for e in lines))

    def test_failed_subtask_is_explicitly_reported(self) -> None:
        pool = WorkerPool(
            lambda *_, **__: "   ",
            budget=WorkerBudget(max_workers=1, per_worker_passes=2),
        )
        report = pool.run_goal("Write 2 sections")
        self.assertEqual(report.missing_task_ids, ["w01", "w02"])
        self.assertEqual(report.assembled, "")


if __name__ == "__main__":
    unittest.main()
