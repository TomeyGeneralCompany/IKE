"""Controller-owned continuation leases. No model call is needed to check a draft."""
import ast
import re
import time
from .response_style import sentence_count

MARKER = re.compile(r"(?im)^\s*#{1,4}\s*(?:in\s+)?(?:instruction|response|user|assistant)s?\s*:")
WORDS = re.compile(r"[a-z0-9_]+",re.I)


def units(text, code):
    if code:
        for line in text.splitlines(keepends=True):
            if not line.endswith("\n"):
                continue
            try:
                tree=ast.parse(line.strip())
            except (SyntaxError, ValueError, RecursionError):
                continue
            for stmt in tree.body:
                yield ast.dump(stmt)
    else:
        for sentence in re.findall(r"[^.!?\n]+[.!?](?=\s|$)|[^\n]+(?=\n)",text):
            words=WORDS.findall(sentence.lower())
            if len(words)>=3:
                yield " ".join(words)


def looping(items):
    return any(len(items)>=3*k and items[-k:]==items[-2*k:-k]==items[-3*k:-2*k]
               for k in range(1,5))


def advances(items, done, code):
    new=set()
    for item in items:
        if item in done or item in new: continue
        if not code:
            tokens=set(item.split())
            if any(len(tokens & set(old.split())) >= .85*max(len(tokens),len(set(old.split())))
                   for old in done|new):
                continue
        new.add(item)
    return new


def target(question):
    match=re.search(r"(?i)\b(\d{1,5})[ -]+(words?|paragraphs?|sections?|sentences?|items?|steps?)\b",question)
    return (int(match[1]),match[2].lower().rstrip("s")) if match else None


def met(text, goal):
    n,kind=goal
    if kind=="word": return len(WORDS.findall(text))>=n
    if kind=="sentence": return sentence_count(text)>=n
    if kind=="paragraph": return len(re.split(r"\n\s*\n",text.strip()))>=n
    return len(re.findall(r"(?m)^\s*(?:#{1,5}\s+|[-*]\s+|(?:Step |Section )?\d+[.): ]+)",text))>=n


def drive(question, spec, produce, cancelled, *, max_turns=64, max_tokens=16384):
    """Grant another window on observed progress. Preserve work on interruption."""
    stats=dict(tokens_generated=0,turns=0,repairs=0,ttft_ms=0,elapsed_s=0,tok_per_sec=0,kv_reused_tokens=0)
    code=spec.name=="code"
    task=question.rsplit("Current question: ",1)[-1]
    source=""
    if task.startswith("Reading passage:") and "\n\nQuestion: " in task:
        source,task=task.split("\n\nQuestion: ",1)
        task=task.splitlines()[0]
    goal=None if code else target(task)
    def run():
        start=time.monotonic()
        text=""
        done=set()
        budget=spec.max_new_tokens
        reason="turn_limit"
        redirect=""
        for turn in range(max_turns):
            if cancelled(): return
            room=max_tokens-stats["tokens_generated"]
            if room<=0:
                reason="token_limit"
                break
            chunks,metrics=produce(text,min(room,budget),redirect)
            stats["turns"]+=1
            before=text
            interrupted=""
            try:
                for chunk in chunks:
                    if cancelled(): return
                    text+=chunk
                    marker=MARKER.search(text,max(0,len(text)-len(chunk)-80))
                    if marker:
                        text=text[:marker.start()].rstrip()
                        interrupted="boundary"
                        break
                    if "\n" in chunk or (not code and re.search(r"[.!?]",chunk)):
                        if looping(list(units(text[-3500:],code))):
                            interrupted="loop"
                            break
            finally:
                if hasattr(chunks,"close"): chunks.close()
            count=metrics.get("tokens_generated",0)
            stats["tokens_generated"]+=count
            stats["kv_reused_tokens"]+=metrics.get("kv_reused_tokens",0)
            if turn==0:stats["ttft_ms"]=metrics.get("ttft_ms",0)
            stop=interrupted or metrics.get("stopped_by","eos")
            if stop=="loop":
                if stats["repairs"] or room<=count:
                    text=before
                    reason="repetition"
                    break
                # Discard the failed segment and give a concrete correction once.
                text=before
                stats["repairs"]+=1
                redirect=("Use a different algorithm. Avoid repeating operations. Finish the implementation."
                          if code else "Develop the next point directly. Do not repeat earlier sentences.")
                continue
            redirect=""
            if stop=="context_limit":
                reason=stop
                break
            if stop!="max_tokens" and (not goal or met(text,goal) or stop=="boundary"):
                reason=stop
                break
            fresh=advances(units(text,code),done,code)
            if source and fresh:
                from .synthesis import issue
                # Check complete sentences only. The last sentence may straddle windows.
                end=max(text.rfind(c) for c in ".!?")
                if end<0 or issue(text[:end+1],source):
                    reason="unsupported"
                    text=before
                    break
            if not fresh or not count or text==before:
                if before and not fresh:text=before
                reason="no_progress"
                break
            done.update(fresh)
            if goal and stop!="max_tokens" and not met(text,goal):
                redirect=f"Continue the same answer to reach {goal[0]} {goal[1]}s in total. Add new material."
            if goal and met(text,goal) and text.rstrip().endswith((".","?","!")):
                reason="target"
                break
            if spec.name=="concise" and not goal:
                reason="max_tokens"
                break
            budget=min(768,budget+max(32,budget//2))
        secs=max(1e-6,time.monotonic()-start)
        stats.update(stopped_by=reason,elapsed_s=secs,tok_per_sec=stats["tokens_generated"]/secs,
                     progress_units=len(done))
        if text and not cancelled(): yield text
    return run(),stats
