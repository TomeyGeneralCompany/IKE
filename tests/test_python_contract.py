"""Replay reviewed static fixtures from training job 155314332513. No model download."""
import tempfile
from pathlib import Path

from ancestor.base_transfer import CAPABILITY_CODE_PROBES, _evaluate_python_code_probe
from ancestor.live_controller import LiveController
from ancestor.python_contract import repair
from ancestor.replay import programming_examples

DRAFTS = [
    [
        "def fib(n):\n    if n < 0:\n        return 0\n    elif n == 0:\n        return 1\n    elif n == 1:\n        return 1\n    else:\n        return fib(n - 1) + fib(n - 2)",
        "def is_palindrome(s):\n    return s.lower() == s[::-1]",
        "def sum_evens(nums):\n    total = 0\n    for num in nums:\n        if num % 2 == 0:\n            total += num\n    return total",
        "def fizzbuzz(n):\n    if n == 15:\n        return 'FizzBuzz'\n    elif n == 3:\n        return 'Fizz'\n    elif n == 5:\n        return 'Buzz'\n    else:\n        return str(n)"
    ],
    [
        "def fib(n):\n    if n < 0:\n        return 0\n    elif n == 0:\n        return 1\n    elif n == 1:\n        return 1\n    else:\n        return fib(n - 1) + fib(n - 2)",
        "def is_palindrome(s):\n    return s.lower() == s[::-1].lower()",
        "def sum_evens(nums):\n    total = 0\n    for num in nums:\n        if num % 2 == 0:\n            total += num\n    return total",
        "def fizzbuzz(n):\n    if n == 15:\n        return 'FizzBuzz'\n    elif n == 3:\n        return 'Fizz'\n    elif n == 5:\n        return 'Buzz'\n    else:\n        return str(n)"
    ]
]


def test_saved_native_and_cpu_drafts_through_chat():
    with tempfile.TemporaryDirectory() as home:
        controller = LiveController.startup(home=Path(home))
        controller.online = False
        for drafts in DRAFTS:
            for probe, draft in zip(CAPABILITY_CODE_PROBES, drafts, strict=True):
                stream, stats = controller.review(
                    probe["prompt"], lambda prompt: (draft, {"tokens_generated": 40}))
                output = "".join(stream)
                assert output.strip() == repair(probe["prompt"], draft)[0].strip(), (output, stats)
                result = _evaluate_python_code_probe(output, probe["func_name"], probe["assertions"])
                assert result["passed"], (output, result)


def test_unrelated_functions_and_negation():
    source = "def band(k):\n    if k == 7:\n        return 'yes'\n    else:\n        return 'no'"
    prompt = "Write a Python function band(k) returning 'yes' if k is divisible by 7."
    fixed, changes = repair(prompt, source)
    assert changes == ["divisibility"]
    assert "k % 7 == 0" in fixed
    assert repair(prompt, fixed) == (fixed, [])
    for other in [prompt.replace("is divisible", "is not divisible"), prompt.replace("band", "other"),
                  prompt.replace("7.", "7.5."), prompt.replace("yes", "odd")]:
        assert repair(other, source) == (source, [])
    assert repair(prompt, "def band(k):") == ("def band(k):", [])


def test_training_contracts():
    # Only the hand-authored examples in the repository are run here.
    cases = {
        "batch_count": [((0, 4), 0), ((9, 4), 3)],
        "aligned": [((28, 7), True), ((29, 7), False)],
        "same_label": [(("New York", "newyork"), True), (("a", "b"), False)],
        "remaining": [((2, 7), 0), ((8, 3), 5)],
        "growth": [((0,), 3), ((3,), 24)],
        "count_over": [(([2, 3, 4], 3), 1)],
        "unique_order": [(([2, 1, 2],), [2, 1])],
        "first_index": [(([], 4), -1), (([4, 4], 4), 0)],
        "span": [(([],), 0), (([-1, 5],), 6)],
        "within": [((2, 2, 4), True), ((4, 2, 4), False)],
        "totals": [(([("a", 2), ("a", 5)],), {"a": 7})],
        "tail": [(([1, 2], 0), []), (([1, 2], 1), [2])],
    }
    for row in programming_examples():
        scope = {}
        exec(row["response"], scope)
        name = row["source_id"].split(":")[1]
        for args, expected in cases.pop(name):
            assert scope[name](*args) == expected
    assert not cases
