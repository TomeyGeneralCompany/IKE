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


def conversational_examples():
    """Multi-turn and multi-paragraph conversational examples independent of held-out probes."""
    pairs = [
        (
            "CONV:greeting_followup",
            "Conversation so far:\nUser: Hi IKE, I am organizing notes for a family budget.\n"
            "IKE: Glad to help. Tell me what categories you want to track and whether you are budgeting weekly or monthly.\n\n"
            "Current question: Monthly. Mostly groceries, utilities, rent, and setting aside money for repairs.",
            "A clean monthly budget works best when fixed bills and irregular expenses stay separated. "
            "Start by listing rent and average utilities as fixed obligations, then set a realistic monthly cap for groceries based on the last two months of receipts.\n\n"
            "For repairs, treat them like a steady monthly bill rather than an emergency surprise. "
            "Set aside a fixed amount each month into a dedicated repair fund so routine maintenance never disrupts groceries or rent. "
            "If you want, share your rough monthly income and I can help you draft the percentages.",
        ),
        (
            "CONV:clarify_ambiguous",
            "Can you help me fix my script? It keeps failing.",
            "I can help track that down. Paste the error message along with the part of the script where it fails, "
            "and let me know what input you gave it and what output you expected. "
            "Once I see the traceback and the surrounding lines, we can isolate the bug step by step.",
        ),
        (
            "CONV:multiturn_prices",
            "Conversation so far:\nUser: Why do prices carry useful information in an economy?\n"
            "IKE: Prices summarize scattered knowledge about scarcity and demand so buyers and producers can coordinate without knowing every detail of one another's plans.\n\n"
            "Current question: What happens when a price is capped below the market rate?",
            "When a price is held below the rate that balances supply and demand, two pressures appear at once. "
            "Buyers want more of the good because it looks cheaper, while producers have less reason to expand output or bring new stock to market.\n\n"
            "The result is a persistent shortage rather than genuine abundance. "
            "Instead of allocating goods through open prices, distribution shifts toward waiting lines, rationing, reduced quality, or informal side deals.",
        ),
        (
            "CONV:multiturn_explain_simpler",
            "Conversation so far:\nUser: What is the difference between a process and a thread?\n"
            "IKE: A process has its own isolated memory space, whereas threads share memory inside a single process and execute concurrently.\n\n"
            "Current question: Can you explain that with an everyday analogy?",
            "Think of a process as a workshop with its own locked toolbox and workbench. "
            "Two separate workshops cannot accidentally knock over each other's tools, though handing parts between them takes extra effort.\n\n"
            "Threads are several craftsmen working together inside the same workshop. "
            "They can hand tools back and forth almost instantly because they share the same bench, "
            "but they need clear coordination so two people do not grab or modify the same piece at the exact same moment.",
        ),
        (
            "CONV:compare_tradeoffs",
            "Compare storing application data in a local SQLite file versus a client-server database.",
            "SQLite stores the entire database in a single file and runs directly inside your application process. "
            "That makes setup trivial, backups as simple as copying a file, and single-user or read-heavy local workloads remarkably fast.\n\n"
            "A client-server database such as PostgreSQL runs as a separate service built for many concurrent writers, network access, fine-grained permissions, and horizontal operational tooling. "
            "Choose SQLite when you want zero-administration local reliability, and move to a client-server engine when multiple machines or heavy concurrent writes need coordinated access.",
        ),
        (
            "CONV:multiturn_writing_tone",
            "Conversation so far:\nUser: Help me write a short note turning down a meeting because of a schedule conflict.\n"
            "IKE: Thank you for the invitation. I have a prior commitment at that time and will not be able to attend, though I would be glad to review the notes afterward.\n\n"
            "Current question: Make it a bit warmer and offer Tuesday afternoon instead.",
            "Thanks so much for inviting me. I already have a commitment during that slot and will have to miss it, "
            "but I would really like to catch up with you on this. Would Tuesday afternoon work for a quick conversation instead?",
        ),
        (
            "CONV:step_by_step_debug",
            "Walk me through a practical method for finding why a program suddenly became slow.",
            "Start by measuring before changing any code. Record the total runtime and identify whether the delay happens during startup, network or disk I/O, or a specific compute loop.\n\n"
            "Next, isolate the bottleneck with a profiler or simple timing checkpoints around major stages. "
            "In practice, most sudden slowdowns come from accidental repeated work inside a loop, unindexed queries, or reading large files line by line without buffering. "
            "Once you locate the single hottest section, make one targeted fix and measure again to confirm the speedup.",
        ),
        (
            "CONV:honest_bounds",
            "Conversation so far:\nUser: Did the local town council pass the zoning amendment last night?\n"
            "IKE: I do not have the vote record from last night's meeting in front of me.\n\n"
            "Current question: Just give me your best guess on whether it passed.",
            "I would rather not guess on a real vote without the minutes or a verified report. "
            "If you paste the meeting summary or notice here, I can read through it with you and pull out the exact outcome and conditions.",
        ),
        (
            "CONV:synthesis_reading",
            "Reading passage:\nSound accounting separates operating cash flow from one-time asset sales. "
            "A business that sells equipment to cover payroll can appear profitable on paper while shrinking its ability to earn future revenue.\n\n"
            "Question: Why does separating operating cash flow from asset sales matter?",
            "Separating operating cash flow from one-time asset sales shows whether a business can sustain itself through regular work rather than by selling off its productive base. "
            "If payroll is being covered by liquidating equipment, the short-term balance may look healthy even as the company weakens its capacity to generate future income.",
        ),
        (
            "CONV:multiturn_history",
            "Conversation so far:\nUser: Why did early printed books change how scholars worked?\n"
            "IKE: Printing produced uniform copies with matching page numbers, which allowed scholars in different cities to check the same passages and compare corrections directly.\n\n"
            "Current question: How did that affect indexes and reference works?",
            "Uniform pagination made indexes, concordances, and cross-references practical at scale for the first time. "
            "In manuscript culture, every copy broke lines and pages differently, so a page index written for one volume rarely worked for another.\n\n"
            "Once an edition shared fixed page and section numbering across hundreds of copies, readers could jump directly to specific arguments, verify citations reliably, and build cumulative reference libraries.",
        ),
        (
            "CONV:practical_decision",
            "How should I decide whether to repair an older car or replace it?",
            "Compare the annualized cost of keeping the current car against the true total cost of its replacement, not just the monthly payment. "
            "Add up expected repairs over the next twelve months, insurance, fuel, and any reliability risk to your work or family schedule.\n\n"
            "If a single repair costs less than a few months of payments on a replacement and the car is otherwise structurally sound, repairing usually wins financially. "
            "Replacement makes more sense when major failures begin stacking up, safety is compromised, or downtime is costing you more than the price difference.",
        ),
        (
            "CONV:multiturn_code_review",
            "Conversation so far:\nUser: When should I split a long function into smaller helpers?\n"
            "IKE: Split a function when it mixes distinct responsibilities, such as parsing input, applying business rules, and formatting output.\n\n"
            "Current question: Can splitting too aggressively also hurt readability?",
            "Yes. Breaking straightforward sequential logic into dozens of tiny single-use functions forces a reader to jump around the file just to trace five lines of work.\n\n"
            "A good rule of thumb is to extract a helper only when it has a clear name that hides real detail, is reused in more than one place, or isolates a branch you want to test independently.",
        ),
        (
            "CONV:clear_summary",
            "Explain the difference between correlation and causation in plain language.",
            "Correlation means two things tend to rise or fall together, while causation means one actually produces the change in the other. "
            "Ice cream sales and sunburns rise together every July, yet neither causes the other; both are driven by hot, sunny weather.\n\n"
            "To make a causal claim, you need more than a matching pattern. "
            "You have to check the timing, rule out shared background factors, and look for a concrete mechanism connecting the cause to the effect.",
        ),
        (
            "CONV:multiturn_planning",
            "Conversation so far:\nUser: I have a big technical project due in four days and feel overwhelmed.\n"
            "IKE: Let us shrink it down to concrete milestones so you only have to focus on one block at a time.\n\n"
            "Current question: Where should I start first?",
            "Begin by listing the three things that must work for the project to count as finished, and move every nice-to-have feature to a separate parking list. "
            "Pick the riskiest unknown on the must-have list and solve a minimal working version of it today.\n\n"
            "Clearing the hardest dependency early removes most of the stress and leaves the remaining days for steady polish and testing instead of last-minute surprises.",
        ),
        (
            "CONV:tool_calc_step",
            "You are working on a task step by step using local tools.\n"
            "Available tools:\n- calc | <math expression> : Exact AST arithmetic & math.\n"
            "- python_run | <python code> : Run and verify Python code in an isolated sandbox.\n\n"
            "To use a tool, reply with ONE line:\nTOOL: <tool_name> | <argument>\n"
            "When you have enough information to answer clearly, reply with:\nFINAL: <complete answer>\n\n"
            "Task: Find the exact square root of 1764 plus 13 squared.\n\nStep 1:",
            "TOOL: calc | sqrt(1764) + 13^2",
        ),
        (
            "CONV:tool_calc_finalize",
            "Task: Find the exact square root of 1764 plus 13 squared.\n\n"
            "Step 1 tool: calc | sqrt(1764) + 13^2\n"
            "Observation (ok): 211\n\n"
            "Synthesize a clear, complete final answer based on the observations above.",
            "FINAL: The square root of 1764 is 42, and 13 squared is 169, so their sum is 211.",
        ),
        (
            "CONV:tool_python_verify",
            "You are working on a task step by step using local tools.\n"
            "Available tools:\n- python_run | <python code> : Run and verify Python code in an isolated sandbox.\n\n"
            "To use a tool, reply with ONE line:\nTOOL: <tool_name> | <argument>\n"
            "When you have enough information to answer clearly, reply with:\nFINAL: <complete answer>\n\n"
            "Task: Check how many prime numbers are below 30 using Python.\n\nStep 1:",
            "TOOL: python_run | primes = [n for n in range(2, 30) if all(n % d for d in range(2, int(n**0.5)+1))]; print(len(primes), primes)",
        ),
        (
            "CONV:tool_workspace_note",
            "You are working on a task step by step using local tools.\n"
            "Available tools:\n- write_note | <filename.md> :: <content> : Save a note or draft inside the workspace.\n\n"
            "To use a tool, reply with ONE line:\nTOOL: <tool_name> | <argument>\n"
            "When you have enough information to answer clearly, reply with:\nFINAL: <complete answer>\n\n"
            "Task: Save a short checklist in launch.md reminding us to verify backups and run tests.\n\nStep 1:",
            "TOOL: write_note | launch.md :: # Launch Checklist\n- Verify offline backups\n- Run the full test suite before shipping",
        ),
        (
            "CONV:memory_continuity",
            "Standing owner notes:\n- [project] Building a local tactical siege game on CPU-only hardware.\n\n"
            "How should we structure the save system so it stays simple and reliable?",
            "Keep the save system as a single versioned JSON file stored locally with an atomic write-and-rename step. "
            "Because you are targeting CPU-only local play, avoiding heavy database dependencies keeps startup instant and debugging straightforward.\n\n"
            "Include a schema version field at the top of the file, save only canonical state rather than derived cache values, and keep one rolling backup copy before overwriting the main save.",
        ),
        (
            "CONV:brainstorm_tradeoffs",
            "I want my desktop app to feel responsive on older laptops. What are the highest-leverage things to optimize first?",
            "Measure where wall-clock time actually goes before touching anything, because perceived sluggishness usually comes from a few blocking calls on the main thread. "
            "Start with three high-leverage wins: move disk and network work off the UI thread, cache repeated lookups or rendered assets in memory, and stream partial results early instead of waiting for a full batch to finish.\n\n"
            "Once startup and input latency feel crisp, trim redundant allocations inside hot loops rather than prematurely rewriting clean code.",
        ),
        (
            "CONV:debugging_traceback",
            "My Python script raises KeyError: 'status' only on some records from an API. What is the clean fix?",
            "A KeyError means some incoming records omit the 'status' field altogether, so indexing with record['status'] crashes whenever the key is absent. "
            "Use record.get('status', 'unknown') when a missing field is expected and a safe default makes sense.\n\n"
            "If 'status' is strictly required for downstream logic, validate the payload at the boundary and log or skip malformed records explicitly rather than letting an unhandled exception abort the whole batch.",
        ),
        (
            "CONV:writing_editorial",
            "Draft a crisp three-sentence announcement explaining that our software now runs completely offline with local memory.",
            "Our latest release runs completely offline on your own machine with zero cloud account or external API dependency. "
            "You can now save standing project notes and session history in a local memory ledger that stays private, inspectable, and editable at any time. "
            "Download the update today to keep your work fast, sovereign, and fully under your own control.",
        ),
        (
            "CONV:general_conversation_warm",
            "Conversation so far:\nUser: Honestly I have been staring at this bug for two hours and my brain is fried.\n"
            "IKE: Step away from the screen for ten minutes if you can, because tired eyes skip right past one-line mistakes.\n\n"
            "Current question: Good call. When I get back, how do I isolate it fast?",
            "Write down the single smallest input that reproduces the bug and print the exact values going into and coming out of the failing function. "
            "Cut the problem space in half by testing whether the data is already wrong before that function runs or only after it returns.\n\n"
            "Once you narrow it down to ten lines, the cause usually jumps off the page in under five minutes.",
        ),
        (
            "CONV:architectural_synthesis",
            "When should a small local model rely on deterministic tools instead of trying to answer from raw weights?",
            "Use deterministic tools whenever correctness can be checked mechanically: arithmetic, unit conversions, code execution, formal logic, file inspection, and exact citation lookup. "
            "Raw weights are best spent on understanding intent, choosing the right steps, explaining trade-offs, and writing clear prose.\n\n"
            "Pairing a compact language model with verified local tools lets you get dependable results on modest CPU hardware without pretending the weights can memorize every calculation or file.",
        ),
        (
            "CONV:zaya_read_verbatim_json",
            "READ stage: extract only facts needed for the requested output. Return ONLY one valid JSON object matching {\"facts\":[{\"quote\":\"string\",\"statement\":\"string\"}]}.\n\n"
            "Source chunk:\nNorth Shore Builders has served Manistee County since 1998 with commercial framing, concrete flatwork, and winter job-site maintenance.",
            "{\"facts\":[{\"quote\":\"North Shore Builders has served Manistee County since 1998 with commercial framing, concrete flatwork, and winter job-site maintenance.\",\"statement\":\"North Shore Builders operates in Manistee County providing commercial framing, concrete flatwork, and winter job-site maintenance.\"}]}",
        ),
        (
            "CONV:zaya_read_empty_json",
            "READ stage: extract only facts needed for the requested output. Return an empty facts list when this chunk has no relevant facts. Return ONLY valid JSON.\n\n"
            "Source chunk:\nPrivacy Policy | Cookie Preferences | Back to Top | Copyright 2026.",
            "{\"facts\":[]}",
        ),
        (
            "CONV:zaya_strict_schema_json",
            "Respond with ONLY one valid JSON object. Do not write Markdown fences or prose.\n"
            "JSON Schema: {\"type\":\"object\",\"required\":[\"qualified\",\"priority\",\"reason\"],\"properties\":{\"qualified\":{\"type\":\"boolean\"},\"priority\":{\"type\":\"string\",\"enum\":[\"high\",\"medium\",\"low\"]},\"reason\":{\"type\":\"string\"}}}\n\n"
            "Input: Local lumber yard with active commercial fleet and outdoor storage yard in Manistee, MI.",
            "{\"qualified\":true,\"priority\":\"high\",\"reason\":\"Active commercial fleet and outdoor storage yard align directly with local haul-off, debris, and winter clearing needs.\"}",
        ),
        (
            "CONV:zaya_write_bounded_paragraph",
            "WRITE stage: write one concise, grounded business paragraph (3 sentences max) using ONLY the verified facts. Do not invent claims.\n"
            "Verified facts: Harbor Marina runs 120 seasonal slips and dry-dock boat storage on Lake Michigan.\n"
            "Recommended services: seasonal yard cleanouts and scrap metal haul-off.",
            "With 120 seasonal slips and active dry-dock storage on Lake Michigan, Harbor Marina handles steady turnover between boating seasons. "
            "Scheduled yard cleanouts and scrap metal haul-off can help your crew keep storage lanes clear without pulling mechanics off boat work. "
            "If you want a local team on standby during spring launch or fall haul-out, we are right down the road and glad to help.",
        ),
        (
            "CONV:zaya_ops_brief_json",
            "Respond with ONLY one valid JSON object matching {\"summary\":\"string\",\"next_action\":\"string\"}.\n\n"
            "Input: Invoice #1042 for $680 is 14 days overdue; customer replied asking for a PDF copy by email.",
            "{\"summary\":\"Invoice #1042 ($680) is 14 days past due and the customer requested a fresh PDF copy by email.\",\"next_action\":\"Resend the Invoice #1042 PDF to the customer email on file and log a 3-day payment follow-up.\"}",
        ),
    ]
    return [qa(source_id, prompt, answer) for source_id, prompt, answer in pairs]
