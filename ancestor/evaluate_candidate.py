"""Run the existing executable suite against an actual standalone model."""
import argparse
import json
from pathlib import Path

from .base_transfer import run_capability_benchmark
from .native_engine import load_ike_model, quantize_int8_cpu
from .training import configure_cpu_threads


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("--profile", choices=("raw", "plain", "brief", "editor"), default="raw")
    parser.add_argument("--precision", choices=("native", "int8"), default="native")
    parser.add_argument("--out", type=Path, default=Path("result.json"))
    args = parser.parse_args()
    configure_cpu_threads()
    model, tokenizer, header = load_ike_model(args.model, device="cpu")
    if args.precision == "int8":
        model = quantize_int8_cpu(model, inplace=True)
    model.response_profile = args.profile
    label = f"{header['payload_sha256']} {args.precision} profile={args.profile}"
    result = run_capability_benchmark(model, tokenizer, model_label=label, output_json=args.out)
    print(args.precision.upper() + "_REPORT " + json.dumps(result))
    passed = (len(result["code"]) == 4 and all(x["passed"] for x in result["code"])
              and len(result["math"]) == 6 and all(x["exact_pass"] for x in result["math"])
              and len(result["english"]) == 3 and all(x["exact_pass"] is not False and
                  x["answer"] for x in result["english"]))
    if not passed:
        raise SystemExit("One or more objective checks failed")
    print("Objective checks passed. Read the two writing responses separately.")


if __name__ == "__main__":
    main()
