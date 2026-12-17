"""Apply the owner residual only while drafting from controller-selected sources."""
from contextvars import ContextVar
from pathlib import Path

ACTIVE=ContextVar("ike_reading",default=False)
FILE=Path(__file__).parent/"books"/"owner.pt"


def attach(model,header):
    if not FILE.is_file():
        return False
    import torch
    from torch.nn.functional import linear
    key,a,b=torch.load(FILE,map_location="cpu",weights_only=True)
    if header.get("payload_sha256")!=key:
        return False
    target=model.model.layers[-1].mlp.down_proj
    device=model.model.embed_tokens.weight.device
    a,b=a.to(device),b.to(device)
    def residual(module,inputs,output):
        if ACTIVE.get():
            delta=linear(linear(inputs[0].float(),a),b)
            return output+delta.to(output)
    target.register_forward_hook(residual)
    return True


def verify():
    from .training import configure_cpu_threads
    from .native_engine import load_ike_model,quantize_int8_cpu
    from .model_store import fetch
    from .base_transfer import run_capability_benchmark
    import torch,json
    configure_cpu_threads()
    model,tok,header=load_ike_model(fetch())
    model=quantize_int8_cpu(model,inplace=True)
    model.response_profile="editor"
    assert attach(model,header)
    sample=torch.tensor([tok.encode("The doctrine of election")])
    with torch.inference_mode():
        original=model(sample)[0]
        token=ACTIVE.set(True)
        adapted=model(sample)[0]
        ACTIVE.reset(token)
        assert not torch.equal(original,adapted) and torch.equal(original,model(sample)[0])
    result=run_capability_benchmark(model,tok,model_label="INT8 with source-conditional owner adapter",output_json="result.json")
    print(json.dumps(result))
    assert len(result["code"])==4 and all(r["passed"] for r in result["code"])
    assert len(result["math"])==6 and all(r["exact_pass"] for r in result["math"])
    assert len(result["english"])==3 and all(r["exact_pass"] is not False and r["answer"] for r in result["english"])


if __name__=="__main__":
    verify()
