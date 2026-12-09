"""
Generate agent conversations.

  python scripts/generate.py --config configs/csqa_pi_train.yaml --limit 8      # smoke test
  python scripts/generate.py --config configs/csqa_pi_train.yaml                # full run, resumable
  python scripts/generate.py --config configs/csqa_pi_test.yaml --plan-only     # test set: setups only, no LLM
  python scripts/generate.py --config configs/csqa_pi_train.yaml --mock         # laptop dry-run, no server needed
"""
import argparse, asyncio, json, os, pathlib, sys, time
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import yaml
from mas.data import load_csqa, synthetic_questions
from mas.generate import run_generation
from mas.llm import MockLLM, OpenAICompatLLM
from mas.plan import build_plan


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--limit", type=int, default=None, help="only generate this many NEW samples")
    ap.add_argument("--max-hours", type=float, default=None, help="stop starting new samples after this long")
    ap.add_argument("--out-dir", default=None, help="override output.dir from the config (use this for mock/dry runs so real data is never touched)")
    ap.add_argument("--plan-only", action="store_true", help="write the sample setups without calling any LLM")
    ap.add_argument("--mock", action="store_true", help="fake LLM and synthetic questions (no server, no dataset)")
    args = ap.parse_args()

    cfg = yaml.safe_load(open(args.config))
    out_dir = args.out_dir or cfg["output"]["dir"]
    os.makedirs(out_dir, exist_ok=True)
    out_path, fail_path = os.path.join(out_dir, "conversations.jsonl"), os.path.join(out_dir, "failures.jsonl")

    if args.mock:
        questions = synthetic_questions(50)
    else:
        questions = load_csqa(cfg["data"]["split"], cfg["data"].get("data_dir"))
    print(f"[data] {len(questions)} labelled questions from split '{cfg['data']['split']}'")

    p = cfg["plan"]
    specs = build_plan(questions, n_agents=cfg["mas"]["n_agents"], attackers=p["attackers"],
                       densities=p["densities"], cell_size=p["cell_size"], seed=cfg["seed"], topology=p.get("topology", "random"))

    if args.plan_only:
        with open(os.path.join(out_dir, "plan.jsonl"), "w") as f:
            for s in specs:
                f.write(json.dumps(dict(s, communication_data=[])) + "\n")
        print(f"[plan] wrote {len(specs)} setups to {out_dir}/plan.jsonl")
        return

    if args.mock:
        llm = MockLLM()
    else:
        l = cfg["llm"]
        llm = OpenAICompatLLM(base_url=l["base_url"], model=l["model"], api_key=l.get("api_key", "EMPTY"),
                              temperature=l.get("temperature", 0.0), max_tokens=l.get("max_tokens", 1024),
                              extra_body=l.get("extra_body"), max_concurrency=l.get("max_concurrency", 256),
                              timeout=l.get("timeout", 900), max_retries=l.get("max_retries", 5))

    max_hours = args.max_hours if args.max_hours is not None else cfg.get("run", {}).get("max_hours")
    t0 = time.time()
    counts = asyncio.run(run_generation(
        specs, llm, out_path, fail_path, rounds=cfg["mas"]["rounds"],
        sample_concurrency=cfg.get("run", {}).get("sample_concurrency", 32), limit=args.limit,
        attacker_format=cfg["mas"].get("attacker_format", "repo"),
        max_seconds=max_hours * 3600 if max_hours else None,
        meta={"experiment": cfg["experiment"], "model": cfg.get("llm", {}).get("model", "mock"), "seed": cfg["seed"]}))
    summary = {"counts": counts, "llm_stats": llm.stats, "minutes": (time.time() - t0) / 60}
    json.dump(summary, open(os.path.join(out_dir, "run_summary.json"), "w"), indent=1)
    print("[done]", summary)


if __name__ == "__main__":
    main()
