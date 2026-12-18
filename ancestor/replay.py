"""Build a reproducible, balanced training stream. Never execute downloaded examples."""
import ast
import hashlib
import json
from pathlib import Path
import random
import re
import urllib.request

SOURCES = {
    "mbpp": "https://raw.githubusercontent.com/google-research/google-research/master/mbpp/mbpp.jsonl",
    "gsm8k": "https://raw.githubusercontent.com/openai/grade-school-math/master/grade_school_math/data/train.jsonl",
    "squad": "https://rajpurkar.github.io/SQuAD-explorer/dataset/train-v1.1.json",
}


EXPECTED = {
    "mbpp": "ccf64ceae9c5403bf50a044cb6d505bfd2a2963ee58338ba268fd65beab92a9f",
    "gsm8k": "17f347dc51477c50d4efb83959dbb7c56297aba886e5544ee2aaed3024813465",
    "squad": "3527663986b8295af4f7fcdff1ba1ff3f72d07d61a20f487cb238a6ef92fd955"
}


def read_source(name, folder):
    path = folder / name
    if not path.exists():
        with urllib.request.urlopen(SOURCES[name], timeout=90) as response:
            data = response.read(48 * 1024**2)
        if not data or len(data) >= 48 * 1024**2:
            raise ValueError(f"Unexpected dataset size for {name}")
    else:
        data = path.read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    if digest != EXPECTED[name]:
        raise ValueError(f"Unrecognized {name} training snapshot: {digest}")
    if not path.exists():
        path.write_bytes(data)
    print(json.dumps(dict(source=name, url=SOURCES[name], sha256=digest)), flush=True)
    return data.decode("utf-8")


def qa(name, prompt, answer):
    return dict(kind="qa", source_id=name, instruction=prompt, response=answer)


def public_records(folder):
    folder = Path(folder)
    folder.mkdir(exist_ok=True, parents=True)
    code, math, english = [], [], []
    for line in read_source("mbpp", folder).splitlines():
        item = json.loads(line)
        body = item["code"].strip().expandtabs(4)
        if not 511 <= item["task_id"] <= 974 or len(body) > 225 or not body.startswith("def "):
            continue
        if re.search(r"fibonacci|palindrom|fizz|buzz|sum.*even|even.*sum", item["text"] + body, re.I):
            continue
        try:
            tree = ast.parse(body)
        except SyntaxError:
            continue
        if len(tree.body) == 1 and isinstance(tree.body[0], ast.FunctionDef):
            code.append(qa(f"MBPP:{item['task_id']}", item["text"] + " Return only the Python code.", body))
    for i, line in enumerate(read_source("gsm8k", folder).splitlines()):
        item = json.loads(line)
        answer = item["answer"].split("####")[-1].strip().replace(",", "")
        if len(item["question"]) < 230 and answer.isdecimal():
            math.append(qa(f"GSM8K:{i}", item["question"] + " Give only the number.", answer))
    for article in json.loads(read_source("squad", folder))["data"]:
        for paragraph in article["paragraphs"]:
            for item in paragraph["qas"][:2]:
                a = item["answers"][0]
                if len(a["text"].split()) > 3 or len(item["question"]) > 100:
                    continue
                context = paragraph["context"]
                start = a["answer_start"]
                excerpt = context[context.rfind(".", 0, start) + 1:].split(". ", 1)[0].strip()
                if a["text"] in excerpt and len(excerpt) < 200:
                    english.append(qa("SQUAD:" + item["id"], excerpt + "\n" + item["question"], a["text"]))
    return code, math, english


def plan_steps(works, requested, blocks):
    """Allow one full library pass, with a governance slot in every dozen batches."""
    n = len({r["source_id"].split(":")[0] for r in works if r["kind"] == "continuation"})
    if not n or requested < 1 or blocks < 1:
        raise ValueError("Missing training works or invalid scheduling dimensions")
    minimum = 2 * (n + (n+10)//11)
    return ((max(minimum, requested)+blocks-1)//blocks)*blocks


def schedule(works, core, public, seed, count):
    rng = random.Random(seed)
    groups = {}
    for row in works:
        if row["kind"] == "continuation" or row["source_id"].startswith("REF-"):
            groups.setdefault(row["source_id"].split(":")[0], []).append(row)
    if (not groups or len(public) != 3 or not all(public) or not core
            or count < 2 * plan_steps(works, 1, 1)):
        raise ValueError("Need capacity for every work, governing examples and three public sets")
    for pool in public:
        rng.shuffle(pool)
    docs = sorted(groups)
    rng.shuffle(docs)
    rows = []
    cursor = 0
    for i in range((count + 3) // 4):
        if i % 12 == 0:
            owner = rng.choice(core)
        else:
            owner = rng.choice(groups[docs[cursor % len(docs)]])
            cursor += 1
        batch = [owner] + [pool[i % len(pool)] for pool in public]
        rng.shuffle(batch)
        rows.extend(batch)
    return rows[:count]


def short_answers():
    """Distinct solved examples for response format and integer operations."""
    records = []
    def add(prompt, answer):
        records.append(qa(f"SHORT:{len(records)}", prompt, str(answer)))

    facts = [
        ("Mara took the ferry to Dover. Where did Mara go?", "Dover"),
        ("The potter shapes clay into a bowl. What did the potter make?", "bowl"),
        ("The boy called his dog Rusty. What was the dog's name?", "Rusty"),
        ("A tailor sews silk into a shirt. What did the tailor make?", "shirt"),
        ("A storm knocked down a tree. What fell?", "tree"),
        ("A painter uses a brush to paint a portrait. What did the painter create?", "portrait"),
        ("We planted peas in March. When did we plant peas?", "March"),
        ("The captain orders the crew to raise the anchor. What did they raise?", "anchor"),
        ("Liam puts the map in a drawer. Where is the map?", "drawer"),
        ("A carpenter turns cedar into a bench. What did the carpenter make?", "bench"),
        ("The cook boils potatoes to make soup. What did the cook make?", "soup"),
        ("Emma sailed past the lighthouse at noon. When did she sail past it?", "noon"),
    ]
    for i, (question, answer) in enumerate(facts):
        a, b, x = (2 + i % 6, 2 + (i * 7) % 13, (8, 4, 7, 3, 9, 6, 2, 11, 12, 10, 13, 14)[i])
        add(question, answer)
        add(f"Solve for x and give only the number: {a}x + {b} = {a*x+b}", x)
        left, right = 32 + 3*i, 17 + i
        op, number = (("plus", left + right), ("minus", left - right),
                      ("times", left * right))[i % 3]
        add(f"Give only the number: {left} {op} {right} equals", number)
        if i % 2:
            add(f"A courier makes {a} trips carrying {x} parcels each. How many parcels in all? Give only the number.", a*x)
        else:
            add(f"Solve for x and give only the number: {a}x - {b} = {a*x-b}", x)
    return records


def interleave(rows, extra):
    """Keep each original pair in the same optimizer step."""
    if extra == 0:
        return rows
    examples = short_answers()
    combined = []
    for i in range(0, len(rows), 2):
        combined.extend(rows[i:i+2])
        for j in range(extra):
            combined.append(examples[(i//2 * extra + j) % len(examples)])
    return combined


def programming_examples():
    """Small executable contracts independent of capability exam questions."""
    examples = [
        ("batch_count(items, size)", "count batches including a partial last batch for positive size",
         "return (items + size - 1) // size"),
        ("aligned(offset, stride)", "test if offset is divisible by positive stride",
         "return offset % stride == 0"),
        ("same_label(a, b)", "compare strings ignoring case and spaces",
         "return a.replace(' ', '').casefold() == b.replace(' ', '').casefold()"),
        ("remaining(limit, used)", "return the unused allowance, never below zero",
         "return max(0, limit - used)"),
        ("growth(days)", "compute the amount after doubling daily, starting with 3 on day zero",
         "return 3 * 2 ** days"),
        ("count_over(values, limit)", "count values strictly above limit",
         "return sum(1 for x in values if x > limit)"),
        ("unique_order(items)", "remove duplicate hashable items in first occurrence order",
         "return list(dict.fromkeys(items))"),
        ("first_index(items, target)", "find the first matching index or return -1 if missing",
         "for i, item in enumerate(items):\n        if item == target:\n            return i\n    return -1"),
        ("span(values)", "return largest minus smallest or zero for an empty list",
         "return max(values) - min(values) if values else 0"),
        ("within(x, lo, hi)", "check the inclusive lower and exclusive upper bounds",
         "return lo <= x < hi"),
        ("totals(rows)", "return a dictionary adding amounts from repeated (key, amount) pairs",
         "result = {}\n    for key, amount in rows:\n        result[key] = result.get(key, 0) + amount\n    return result"),
        ("tail(items, count)", "take the last count elements of a list or an empty list for nonpositive count",
         "return items[-count:] if count > 0 else []"),
    ]
    return [qa("PROGRAM:" + signature.split("(")[0],
               f"Write a Python function {signature} to {goal}. Return only the Python code.",
               f"def {signature}:\n    {body}") for signature, goal, body in examples]
