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


def read_source(name, folder):
    path = folder / name
    if not path.exists():
        with urllib.request.urlopen(SOURCES[name], timeout=90) as response:
            data = response.read(48 * 1024**2)
        if not data or len(data) >= 48 * 1024**2:
            raise ValueError(f"Unexpected dataset size for {name}")
        path.write_bytes(data)
    data = path.read_bytes()
    print(json.dumps(dict(source=name, url=SOURCES[name], sha256=hashlib.sha256(data).hexdigest())), flush=True)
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


def schedule(works, core, public, seed, count):
    rng = random.Random(seed)
    groups = {}
    for row in works:
        if row["kind"] == "continuation":
            groups.setdefault(row["source_id"].split(":")[0], []).append(row)
    if len(groups) != 11 or not all(public) or not core or count < 48:
        raise ValueError("Need 11 works, governing examples, all three public training sets and 48+ samples")
    for pool in public:
        rng.shuffle(pool)
    docs = sorted(groups)
    rng.shuffle(docs)
    rows = []
    for i in range((count + 3) // 4):
        owner = rng.choice(core) if i % 12 == 11 else rng.choice(groups[docs[i % 12]])
        batch = [owner] + [pool[i % len(pool)] for pool in public]
        rng.shuffle(batch)
        rows.extend(batch)
    return rows[:count]
