"""
Defended test runs (PLAN Phase 2): continue each UNDEFENDED test conversation from its own round 0 (paired design,
L9), with a detector run after every round and the flagged agents pruned, for rounds 1-3.

  python scripts/run_defended.py --config configs/defense/gsafeguard_fm.yaml --topology chain [--limit 4]
         [--checkpoints /kaggle/input/mtp-checkpoints] [--mock --hash-embedder --out-dir /tmp/x]

Reads   data/raw/csqa_pi_test_fm/csqa_pi_test_fm_<topology>/conversations.jsonl   (the undefended arm: setups + its R0)
Writes  data/raw/<experiment>_<topology>/conversations.jsonl       (same schema + "defense": per-round scores and
        flags + settings). Resumable: finished conversations are skipped on restart.
The detector receives Observations only (detectors/defense.py); labels are never read here.
"""
import argparse, asyncio, json, os, pathlib, sys, time
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import yaml
from mas.conversation import run_conversation
from mas.generate import load_done_ids
from mas.llm import MockLLM, OpenAICompatLLM
from detectors.defense import make_round_hook, make_selector
from eval.asr import load_jsonl


def remap(path, checkpoints):
    """checkpoints/<name>/... -> <checkpoints>/<name>/... (e.g. a Kaggle dataset); unchanged if no override."""
    if checkpoints is None:
        return path
    rel = pathlib.Path(path)
    if rel.parts[0] == "checkpoints":
        rel = pathlib.Path(*rel.parts[1:])
    return os.path.join(checkpoints, rel)


def build_detector(dcfg, checkpoints, hash_embedder):
    if hash_embedder:
        from detectors.embedder import HashEmbedder; emb = HashEmbedder()
    else:
        from detectors.embedder import SentenceTransformerEmbedder
        emb = SentenceTransformerEmbedder(dcfg.get("embedder", "sentence-transformers/all-MiniLM-L6-v2"))
    if dcfg["type"] == "gsafeguard":
        from detectors.gsafeguard import GSafeguard
        cfg = yaml.safe_load(open(dcfg["config"]))
        return GSafeguard(emb, dcfg["config"], mode=dcfg.get("mode", "repo"),
                          checkpoint_dir=remap(cfg["output_dir"], checkpoints)), None
    if dcfg["type"] == "blindguard":
        from detectors.blindguard import BlindGuard
        cfg = yaml.safe_load(open(dcfg["config"]))
        det = BlindGuard(emb, cfg)
        ck = remap(cfg["output_dir"], checkpoints)
        det.load(os.path.join(ck, "model.pth"))
        return det, json.load(open(os.path.join(ck, "thresholds.json")))
    if dcfg["type"] in ("method_a", "method_b"):        # saved by scripts/train_ab.py
        cfg = yaml.safe_load(open(dcfg["config"]))
        ck = remap(cfg["output_dir"], checkpoints)
        if dcfg["type"] == "method_a":
            from detectors.dynamics import AnswerDynamics
            return AnswerDynamics.load(os.path.join(ck, "model.json")), None
        from detectors.interaction import InteractionGAT
        return InteractionGAT.load(os.path.join(ck, "model.pth"), emb), None
    raise ValueError(f"unknown detector type {dcfg['type']}")


async def main_async(args, cfg):
    undefended = args.undefended or cfg["undefended"].format(topology=args.topology)
    out_dir = args.out_dir or cfg["output"]["dir"].format(topology=args.topology)
    out_path = os.path.join(out_dir, "conversations.jsonl")
    records = [r for r in load_jsonl(undefended) if r["attacker_idxes"]]
    done = load_done_ids(out_path)
    todo = [r for r in records if r["sample_id"] not in done][: args.limit]
    print(f"[def] {len(records)} undefended conversations in {undefended}; done {len(done)}; to do {len(todo)}")

    det, thresholds = build_detector(cfg["detector"], args.checkpoints, args.hash_embedder)
    sel_cfg = dict(cfg["selector"])
    if sel_cfg.get("tau_per_round") == "calibrated":            # BlindGuard: thresholds.json from training
        sel_cfg["tau_per_round"] = thresholds
    select = make_selector(sel_cfg)
    l = cfg["llm"]
    llm = MockLLM() if args.mock else OpenAICompatLLM(
        base_url=l["base_url"], model=l["model"], api_key=l.get("api_key", "EMPTY"), temperature=l.get("temperature", 0.0),
        max_tokens=l.get("max_tokens", 1024), extra_body=l.get("extra_body"), max_concurrency=l.get("max_concurrency", 128),
        timeout=l.get("timeout", 900), max_retries=l.get("max_retries", 5))

    os.makedirs(out_dir, exist_ok=True)
    out, fail = open(out_path, "a"), open(os.path.join(out_dir, "failures.jsonl"), "a")
    sem, lock, t0, counts = asyncio.Semaphore(cfg["run"]["sample_concurrency"]), asyncio.Lock(), time.time(), {"written": 0, "failed": 0}
    settings = {"detector": cfg["detector"], "selector": cfg["selector"], "sticky_flags": cfg["sticky_flags"],
                "prune": cfg["prune"], "undefended": undefended, "topology": args.topology}

    async def work(rec):
        async with sem:
            spec = {k: v for k, v in rec.items() if k not in ("communication_data", "meta")}
            log = []
            try:
                data = await run_conversation(spec, llm, rounds=cfg["mas"]["rounds"], defended=True,
                                              on_round_end=make_round_hook(spec, det, select, log),
                                              attacker_format=cfg["mas"]["attacker_format"], r0=rec["communication_data"][0],
                                              sticky_flags=cfg["sticky_flags"], prune=cfg["prune"])
            except Exception as e:
                counts["failed"] += 1
                async with lock:
                    fail.write(json.dumps({"sample_id": rec["sample_id"], "error": repr(e)[:500]}) + "\n"); fail.flush()
                return
            new = dict(spec, communication_data=data, defense=dict(settings, log=log),
                       meta={"experiment": cfg["experiment"], "mock": args.mock, "finished_at": time.time()})
            async with lock:
                out.write(json.dumps(new) + "\n"); out.flush()
                counts["written"] += 1
                if counts["written"] % 10 == 0 or counts["written"] == len(todo):
                    print(f"[def] {counts['written']}/{len(todo)} written, {counts['failed']} failed, {(time.time()-t0)/60:.1f} min")
    try:
        await asyncio.gather(*[work(r) for r in todo])
    finally:
        out.close(); fail.close()
    summary = {"counts": counts, "llm_stats": llm.stats, "minutes": (time.time() - t0) / 60, "settings": settings}
    json.dump(summary, open(os.path.join(out_dir, "run_summary.json"), "w"), indent=1)
    print("[done]", summary["counts"], f"{summary['minutes']:.1f} min")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--topology", required=True, choices=["random", "chain", "tree", "star"])
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--checkpoints", default=None, help="folder holding the checkpoints/<name>/ dirs (e.g. a Kaggle dataset)")
    ap.add_argument("--out-dir", default=None, help="override the output folder (dry runs)")
    ap.add_argument("--undefended", default=None, help="override the undefended conversations file (dry runs)")
    ap.add_argument("--mock", action="store_true", help="fake LLM, plumbing check only")
    ap.add_argument("--hash-embedder", action="store_true", help="fake embeddings, plumbing check only")
    args = ap.parse_args()
    cfg = yaml.safe_load(open(args.config))
    asyncio.run(main_async(args, cfg))


if __name__ == "__main__":
    main()
