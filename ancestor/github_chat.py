"""Public GitHub chat using the shipping CPU INT8 desktop runtime."""
import html
import json
import os
from pathlib import Path
import re


def messages(kind, event):
    if kind == "issue_comment":
        user = event["comment"]["user"]["id"]
        turns = []
        comments = json.loads(Path("history.json").read_text())
        # Paginated issue comments are chronological. Ignore later replies on re-runs.
        current_id = event["comment"].get("id")
        if current_id is not None:
            comments = [c for c in comments if c["id"] < current_id]
        requests = {c["id"]: c["body"][5:].strip() for c in comments
                    if c["user"]["id"] == user and c["body"].startswith("/ike ")}
        for c in comments:
            if c["user"]["login"] != "github-actions[bot]":
                continue
            m = re.fullmatch(r"<!-- ike:(\d+) -->\n<pre>(.*?)</pre>", c["body"], re.S)
            if m and int(m[1]) in requests:
                turns.append((requests[int(m[1])], html.unescape(m[2])))
        return turns[-96:], [event["comment"]["body"][5:].strip()]
    if kind == "workflow_dispatch":
        return [], [event["inputs"]["message"]]
    return [], ["How are you?", "I’m doing pretty good, thanks!", "Hey Ike, how’re you doing today?",
                "hey hows it going", "hey hows it going what is 17 times 19?", "thanks", "now add 5", "hmm",
                "What is 12 times 3? And who are you?", "What was the second one?", "What do you believe?",
                "Would you mind calculating 23 times 4?", "What is 2+3?", "What did we say about 23 times 4?",
                "What did we say about guiding principles?",
                "What is evolution?", "Look up photosynthesis", "Where did you get that?", "That doesn’t follow.", "Look up plate tectonics", "What is your worldview?", "Does God's love mean that he must be inclusive and tolerant of sin?",
                "Elaborate", "What is justification by faith?", "Explain the role of prayer in the Christian life.", "What is 17 times 19?",
                "Why is socialism stupid?", "Compare Knox and Calvin on faith.",
                "Compare Kirby and Hooker on eternal law.", "What does Knight say about uncertainty?",
                "How do Fetter and Wieser explain value?", "Explain Fetter’s account of capital.",
                "Premise: Private property enables voluntary exchange.",
                "Premise: Voluntary exchange produces market prices.",
                "How does private property lead to market prices?",
                "Dispute: Voluntary exchange produces market prices.",
                "Does that still follow?", "North acquired Pine.", "Did Pine acquire North?",
                "Correction: Pine acquired North.", "Who bought North?",
                "/prove C → M; M → P; ¬P; therefore ¬C",
                "A only if B; B; therefore A",
                "/prove A; ¬A; therefore B",
                "/datalog parent(ada,bob); parent(bob,cal); grand(X,Z) :- parent(X,Y), parent(Y,Z); ?- grand(ada,cal)"]


def main():
    from .desktop import load_runtime, conversation_prompt
    from .model_store import fetch
    kind = os.environ["GITHUB_EVENT_NAME"]
    turns, questions = messages(kind, json.loads(Path(os.environ["GITHUB_EVENT_PATH"]).read_text()))
    runtime, _ = load_runtime(fetch(), True)
    if kind=="push":
        from .source_adapter import FILE as OWNER_ADAPTER_FILE
        if OWNER_ADAPTER_FILE.is_file():
            import torch
            owner_key = torch.load(OWNER_ADAPTER_FILE, map_location="cpu", weights_only=True)[0]
            if getattr(runtime.tokenizer, "ike_payload", None) == owner_key:
                assert runtime.model.owner_adapter_active
        # Probe unlisted English neighbors using only the installed embedding table.
        similarity = runtime.controller.word_similarity
        before = runtime._kv_cache.seq_len
        scores = similarity.sentences("Who bought Pine?", ["Which firm acquired Pine?", "What makes water evaporate?"])
        print("Contextual scores", scores, flush=True)
        assert len(scores) == 2 and all(-1.001 <= x <= 1.001 for x in scores)
        assert runtime._kv_cache.seq_len == before
        for word, related, distractor in [("aircraft","airplane","banana"), ("dog","puppy","window"),
                                          ("ocean","sea","desk"), ("rainfall","precipitation","pencil")]:
            scores = similarity((word,), [(related,), (distractor,)])
            print("Word similarity", word, related, distractor, scores, flush=True)
            assert all(-1.001 <= x <= 1.001 for x in scores)
    runtime.model.response_profile = "editor"
    output = []
    for q in questions:
        question = q.strip()
        if not question:
            raise ValueError("Enter a message")
        prompt, rail = conversation_prompt(runtime, question, turns, None)
        chunks, stats = runtime.stream(prompt, rail=rail, question=question, turns=turns)
        answer = "".join(chunks).strip()
        if not answer:
            raise ValueError("Empty answer")
        rendered = html.escape(answer)
        if kind == "push":
            print(answer, stats["review"], stats.get("search_count"), "links", len(set(re.findall(r"https://[^/ ]+",answer))), flush=True)
            assert not re.search(r"\b(?:thus|therefore|however)[., ]*$", answer, re.I)
            assert "the controller" not in answer.casefold()
            if question == "hey hows it going what is 17 times 19?":
                assert answer == "323" and stats["attempts"] == 0
            if question in ("Would you mind calculating 23 times 4?", "What did we say about 23 times 4?"):
                assert answer == "92" and not stats["attempts"] and not stats["web_lookup"]
                if question.startswith("What did"):
                    assert stats["response_strategy"] == "recall"
            if question == "What did we say about guiding principles?":
                assert stats["response_strategy"] == "recall" and not stats["attempts"]
                assert "Reformed Protestant" in answer and not stats["web_lookup"]
            if question == "How does private property lead to market prices?":
                assert stats["review"] == "Premise path" and len(stats["sources"]) == 2
            if question in ("Did Pine acquire North?", "Does that still follow?"):
                assert stats["review"] == "Open question" and not stats["attempts"]
            if question == "Who bought North?":
                assert "Pine" in answer and stats["review"] == "Supported by premises"
            if question.startswith(("/prove", "/datalog", "A only if")):
                assert not stats["attempts"] and not stats["web_lookup"]
                assert stats["response_strategy"] == "formal_verification"
                if question.startswith("/prove C"):
                    assert stats["review"] == "Supported by premises" and len(stats["sources"]) == 3
                elif question.startswith("/datalog"):
                    assert "grand(ada, cal)" in answer
                elif question.startswith("/prove A"):
                    assert stats["review"] == "Conflicting premises"
                else:
                    assert "Counterexample" in answer and "A = false" in answer
            if question == "now add 5":
                assert answer == "328" and not stats["attempts"]
            if question == "What is 12 times 3? And who are you?":
                assert "1. 36" in answer and "2. I’m IKE" in answer and not stats["attempts"]
            if question == "What was the second one?":
                assert "I’m IKE" in answer and stats["category"] == "followup_recall"
            if question == "What do you believe?":
                assert "Reformed Protestant" in answer
            if question == "hmm":
                assert stats["response_strategy"] == "clarify" and not stats["attempts"] and not stats["sources"]
            if question in questions[:4]:
                assert stats["attempts"]==0 and stats["review"]=="Conversation" and not stats["web_lookup"]
                if question.startswith("I’m"):
                    assert "Glad" in answer
            if question in ("What is evolution?", "Look up photosynthesis", "Why is socialism stupid?"):
                assert stats["web_lookup"] and "https://" in answer,answer
            if question=="Look up photosynthesis":
                assert re.search(r"(?m)^“[^\n]*photosynthesis[^\n]*[.!?]”$",answer,re.I),answer
            if question in ("Look up photosynthesis","Look up plate tectonics"):
                assert len(stats["sources"])>=2 and stats["search_count"]<=4,answer
            if question=="Where did you get that?":
                assert stats["review"]=="Prior evidence" and not stats["web_lookup"]
            if question=="That doesn’t follow.":
                assert stats["search_count"] and "photosynthesis" in answer.lower()
            if "worldview" in question:
                assert "Reformed Protestant" in answer
            if "inclusive" in question:
                assert "Christ" in answer and "WORK-002" in answer
            if "justification" in question:
                assert "faith alone" in answer and "WORK-011" in answer and "¶12" in answer
            if question.startswith("Compare"):
                assert answer.count("[REF-")>=2 and "“" in answer
                assert stats["review"] in ("Source-based draft","Interpretation")
                assert len(answer.split("“")[0].split())>12
                if "Kirby" in question:
                    lead=answer.split("“")[0]
                    assert "Kirby" in lead and "Hooker" in lead and "standpoint" in lead
                    assert "like angels" not in lead
            if "socialism" in question:
                assert "WORK-012" in answer and "market prices" in answer
                assert re.search(r"(?m)^“[^\n]+[.!?]”$",answer.split("[WORK-012:")[-1]),answer
            if "Knight" in question:
                assert "riskuncertaintyp" in answer
            if question == "Elaborate":
                assert "665" in answer
        output.append(f"### You\n<pre>{html.escape(question)}</pre>\n\n### IKE\n<pre>{rendered}</pre>\n\n{stats['review']} · {stats['elapsed_s']:.2f} seconds\n")
        turns.append((question,answer))
    Path(os.environ["GITHUB_STEP_SUMMARY"]).write_text("\n".join(output),encoding="utf-8")
    Path("answer.json").write_text(json.dumps(rendered), encoding="utf-8")


if __name__ == "__main__":
    main()
