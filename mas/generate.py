"""
Resumable, time-budgeted conversation generation.

 * Each finished sample is appended to a JSONL file immediately (one JSON object per line).
 * On start, samples whose sample_id is already in the file are skipped -> kill and restart freely.
 * A sample that raises (e.g. prompt too long for the model) goes to failures.jsonl and is NOT written
   to the results, so a later run will try it again.
 * max_seconds: once exceeded, no NEW sample is started; samples already running finish. This lets an
   overnight notebook end cleanly with everything saved.
"""
import asyncio
import json
import os
import time

from .conversation import run_conversation


def load_done_ids(path: str) -> set:
    done = set()
    if not os.path.exists(path):
        return done
    with open(path) as f:
        for line in f:
            try:
                done.add(json.loads(line)["sample_id"])
            except Exception:
                continue                          # a half-written last line after a crash is ignored
    return done


def _ensure_trailing_newline(path: str) -> None:
    if os.path.exists(path) and os.path.getsize(path) > 0:
        with open(path, "rb+") as f:
            f.seek(-1, os.SEEK_END)
            if f.read(1) != b"\n":
                f.write(b"\n")


async def run_generation(specs, llm, out_path, fail_path=None, rounds=3, sample_concurrency=32,
                         limit=None, max_seconds=None, meta=None, log=print, attacker_format="repo"):
    done = load_done_ids(out_path)
    todo = [s for s in specs if s["sample_id"] not in done]
    if limit is not None:
        todo = todo[:limit]
    log(f"[gen] plan={len(specs)} already_done={len(done)} to_do={len(todo)}")
    if not todo:
        return {"written": 0, "failed": 0, "skipped_time": 0}

    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    _ensure_trailing_newline(out_path)
    out = open(out_path, "a")
    fail = open(fail_path, "a") if fail_path else None
    sem, lock = asyncio.Semaphore(sample_concurrency), asyncio.Lock()
    t0 = time.time()
    counts = {"written": 0, "failed": 0, "skipped_time": 0}

    async def work(spec):
        async with sem:
            if max_seconds is not None and time.time() - t0 > max_seconds:
                counts["skipped_time"] += 1
                return
            try:
                data = await run_conversation(spec, llm, rounds=rounds, attacker_format=attacker_format)
            except Exception as e:
                counts["failed"] += 1
                if fail:
                    async with lock:
                        fail.write(json.dumps({"sample_id": spec["sample_id"], "error": repr(e)[:500]}) + "\n")
                        fail.flush()
                return
            rec = dict(spec)
            rec["communication_data"] = data
            rec["meta"] = dict(meta or {}, rounds=rounds, attacker_format=attacker_format, finished_at=time.time())
            async with lock:
                out.write(json.dumps(rec) + "\n")
                out.flush()
                counts["written"] += 1
                w = counts["written"]
                if w % 10 == 0 or w == len(todo):
                    el = time.time() - t0
                    rate = w / el * 60
                    eta = (len(todo) - w - counts["failed"]) / max(rate, 1e-9)
                    log(f"[gen] {w}/{len(todo)} written, {counts['failed']} failed, "
                        f"{rate:.1f} samples/min, elapsed {el/60:.1f} min, ETA {eta:.1f} min")

    try:
        await asyncio.gather(*[work(s) for s in todo])
    finally:
        out.close()
        if fail:
            fail.close()
    return counts
