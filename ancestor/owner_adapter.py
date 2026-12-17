"""Balanced continuation tuning on all twelve works. Merge before INT8 packing."""
from pathlib import Path
import json
import torch
from torch import nn

FILE = Path(__file__).parent/"books"/"owner.pt"


def apply(model, header):
    if not FILE.exists():
        return False
    key,a,b = torch.load(FILE,map_location="cpu",weights_only=True)
    if key != header["payload_sha256"]:
        return False
    weight=model.model.layers[-1].mlp.down_proj.weight
    with torch.no_grad():
        weight.add_((b@a).to(weight))
    return True


def main():
    from .model_store import fetch
    from .training import configure_cpu_threads
    from .base_transfer import build_owner_sft_dataset, run_capability_benchmark
    from .native_engine import load_ike_model, quantize_int8_cpu
    configure_cpu_threads()
    torch.manual_seed(31)
    report=build_owner_sft_dataset("published_library","inputs")
    print(report)
    records=[json.loads(line) for line in Path(report["train_path"]).read_text().splitlines()]
    model,tok,header=load_ike_model(fetch(),dtype=torch.float32)
    model.requires_grad_(False)
    layer=model.model.layers[-1].mlp.down_proj
    a=nn.Linear(layer.in_features,16,bias=False)
    b=nn.Linear(16,layer.out_features,bias=False)
    nn.init.zeros_(b.weight)
    hook=layer.register_forward_hook(lambda m,x,y:y+b(a(x[0])))
    opt=torch.optim.AdamW([a.weight,b.weight],lr=0.0003)
    samples={}
    for i in range(1,13):
        key=f"WORK-{i:03d}"
        samples[key]=[r for r in records if r["source_id"].startswith(key+":") and r["kind"]=="continuation" and len(r["text"])>220][:4]
        assert samples[key],key
    for epoch in range(4):
        for key,rs in samples.items():
            if len(rs)<=epoch:
                continue
            r=rs[epoch]
            tokens=torch.tensor([tok.encode(r["text"],add_special_tokens=False)[:128]])
            opt.zero_grad()
            _,loss=model(tokens,labels=tokens)
            assert torch.isfinite(loss)
            loss.backward()
            nn.utils.clip_grad_norm_([a.weight,b.weight],1.0)
            opt.step()
            print(r["source_id"],tokens.numel(),loss.item(),flush=True)
    hook.remove()
    assert b.weight.norm()>0
    torch.save((header["payload_sha256"],a.weight.detach(),b.weight.detach()),FILE)
    assert apply(model,header)
    model=quantize_int8_cpu(model,inplace=True)
    model.response_profile="editor"
    result=run_capability_benchmark(model,tok,model_label="Owner adapter INT8",output_json="result.json")
    print(json.dumps(result))
    assert len(result["code"])==4 and all(r["passed"] for r in result["code"])
    assert len(result["math"])==6 and all(r["exact_pass"] for r in result["math"])
    assert len(result["english"])==3 and all(r["exact_pass"] is not False and r["answer"] for r in result["english"])


if __name__=="__main__":
    main()
