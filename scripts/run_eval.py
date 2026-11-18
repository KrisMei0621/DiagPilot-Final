"""Run one method on a set of logs and compare with the ground truth.

Usage (from the project folder):
    python scripts/run_eval.py baseline                      # 5 real Wokwi logs
    python scripts/run_eval.py react --data synthetic        # synthetic dev cases (needs OPENAI_API_KEY)
    python scripts/run_eval.py plan --data synthetic --type challenging
    python scripts/run_eval.py plan --data synthetic --split heldout   # only for the final report
    python scripts/run_eval.py react --cases normal_01,stuck_01

Results: outputs/<data>/<method>/<case>.json plus summary.json
"""
import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from diagpilot import agent_plan, agent_react, baseline, llm  # noqa: E402
from diagpilot.evaluate import score  # noqa: E402
from diagpilot.labels import load_labels  # noqa: E402
from diagpilot.parser import load_log  # noqa: E402

DATASETS = {
    "real": (ROOT / "data" / "labels" / "ground_truth.csv", ROOT / "data" / "logs"),
    "synthetic": (ROOT / "data" / "synthetic" / "labels.csv", ROOT / "data" / "synthetic" / "logs"),
}


def run_one(method, log, client):
    if method == "baseline":
        start = time.time()
        output = baseline.diagnose(log)
        output["stats"] = {"model_calls": 0, "tool_calls": len(output["trace"]),
                           "input_tokens": 0, "output_tokens": 0, "invalid_submits": 0,
                           "latency_s": round(time.time() - start, 3)}
        return output
    if method == "plan":
        return agent_plan.diagnose(log, client)
    return agent_react.diagnose(log, client)


def short(category, subtype):
    return f"{category}/{subtype}" if subtype else category


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("method", choices=["baseline", "react", "plan"])
    parser.add_argument("--data", choices=list(DATASETS), default="real")
    parser.add_argument("--split", choices=["dev", "heldout", "all"], default="dev")
    parser.add_argument("--type", choices=["standard", "challenging", "safety"], help="only this case type")
    parser.add_argument("--cases", help="comma-separated case ids (overrides --split and --type)")
    args = parser.parse_args()

    label_file, log_dir = DATASETS[args.data]
    labels = load_labels(label_file)
    if args.cases:
        labels = {c: labels[c] for c in args.cases.split(",")}
    else:
        labels = {c: t for c, t in labels.items()
                  if (args.split == "all" or t["split"] == args.split)
                  and (args.type is None or t["case_type"] == args.type)}
    if not labels:
        sys.exit("No cases match these filters.")

    client = None if args.method == "baseline" else llm.make_client()
    out_dir = ROOT / "outputs" / args.data / args.method
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    print(f"{'case':<14}{'expected':<24}{'got':<24}{'ok':<5}{'evid':<6}{'tools':<7}{'tokens':<8}sec")
    for case_id, truth in sorted(labels.items()):
        log = load_log(log_dir / truth["file"])
        output = run_one(args.method, log, client)
        result = score(log, output, truth)
        output["score"] = result
        (out_dir / f"{case_id}.json").write_text(json.dumps(output, indent=2))

        d, s = output["diagnosis"], output["stats"]
        rows.append({"case_id": case_id, "case_type": truth["case_type"], **result, **s})
        expected = short(truth["category"], truth["subtype"]) + ("+" if truth["acceptable"] else "")
        print(f"{case_id:<14}{expected:<24}{short(d['category'], d['subtype']):<24}"
              f"{'yes' if result['correct'] else 'NO':<5}{'yes' if result['evidence_supported'] else 'no':<6}"
              f"{s['tool_calls']:<7}{s['input_tokens'] + s['output_tokens']:<8}{s['latency_s']}")

    # ---- summary
    def summarize(subset):
        n = len(subset)
        lat = sorted(r["latency_s"] for r in subset)
        return {
            "cases": n,
            "correct": sum(r["correct"] for r in subset),
            "evidence_supported": sum(r["evidence_supported"] for r in subset),
            "avg_tool_calls": round(sum(r["tool_calls"] for r in subset) / n, 2),
            "avg_model_calls": round(sum(r["model_calls"] for r in subset) / n, 2),
            "invalid_submits": sum(r["invalid_submits"] for r in subset),
            "median_latency_s": lat[n // 2],
            "input_tokens": sum(r["input_tokens"] for r in subset),
            "output_tokens": sum(r["output_tokens"] for r in subset),
        }

    summary = {"method": args.method, "data": args.data, "split": args.split,
               "model": None if args.method == "baseline" else llm.MODEL,
               "all": summarize(rows), "by_type": {}}
    print("\n(+ = other answers also accepted)")
    for case_type in ("standard", "challenging", "safety"):
        subset = [r for r in rows if r["case_type"] == case_type]
        if subset:
            summary["by_type"][case_type] = t = summarize(subset)
            print(f"{case_type:<12} correct {t['correct']}/{t['cases']}   "
                  f"evidence-supported {t['evidence_supported']}/{t['cases']}")

    a = summary["all"]
    print(f"{'total':<12} correct {a['correct']}/{a['cases']}   evidence-supported {a['evidence_supported']}/{a['cases']}   "
          f"avg tool calls {a['avg_tool_calls']}   median {a['median_latency_s']} s   invalid submits {a['invalid_submits']}")
    if args.method != "baseline":
        price_in, price_out = llm.PRICES.get(llm.MODEL, (0, 0))
        cost = (a["input_tokens"] * price_in + a["output_tokens"] * price_out) / 1_000_000
        summary["estimated_cost_usd"] = round(cost, 4)
        print(f"Tokens in/out {a['input_tokens']}/{a['output_tokens']}   estimated cost ${cost:.4f} ({llm.MODEL})")

    (out_dir / "summary.json").write_text(json.dumps({**summary, "cases": rows}, indent=2))
    print(f"Outputs in {out_dir.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
