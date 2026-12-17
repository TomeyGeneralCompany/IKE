"""User-selected local conversation files."""
import json
from pathlib import Path

def save(path,turns):
    dest=Path(path)
    data=json.dumps({"format":"ike-chat-1","turns":turns},ensure_ascii=False)
    if len(data.encode())>16000000:
        raise ValueError("Conversation exceeds 16 MB.")
    dest.write_text(data,encoding="utf-8")

def load(path):
    src=Path(path)
    if src.stat().st_size>16000000:
        raise ValueError("Conversation exceeds 16 MB.")
    obj=json.loads(src.read_text(encoding="utf-8"))
    if not isinstance(obj,dict) or obj.get("format")!="ike-chat-1":
        raise ValueError("Choose a saved IKE conversation.")
    rows=obj.get("turns")
    if not isinstance(rows,list) or not all(isinstance(r,list) and len(r)==2 and all(isinstance(t,str) for t in r) for r in rows):
        raise ValueError("Invalid conversation.")
    return [tuple(r) for r in rows]
