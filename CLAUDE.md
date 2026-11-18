# CLAUDE.md

Project: leak-controlled replication of three multi-agent defenses (G-Safeguard, BlindGuard, XG-Guard) on one shared pipeline.

**Read first, every session:** `PLAN.md` (what to build, phases, gates, leak-free protocol) and `notes/CODEMAP.md` (what already exists). If this file and `PLAN.md` disagree, stop and ask.

The user is a student who must understand every part of the code and write a report on it. Explain what you built and why in plain language, and keep code easy to read.

## 1. Think before coding

**Don't assume. Don't hide confusion. Surface tradeoffs.**

- State assumptions explicitly. Ask before any choice that changes an experiment, a metric, or a result.
- Decide small implementation details yourself, and record each in `notes/assumptions.md` (value, reason, alternative) so nothing is silent.
- If several interpretations exist, present them; don't pick silently. If a simpler approach exists, say so and push back when warranted.
- If something is unclear and it matters, stop, name what is confusing, and ask.

## 2. Simplicity first

**Minimum code that solves the problem. Nothing speculative.**

- No features beyond what was asked or what `PLAN.md` names.
- No speculative abstraction. Abstractions that `PLAN.md` specifies (`Detector`, `Observation`, selectors) are in scope because several detectors share them.
- Experiment settings (paths, seeds, model names, batch sizes, thresholds) are **required** to come from YAML or CLI flags, never hard-coded. That is not optional "flexibility".
- No error handling for impossible cases. But guards that protect result validity are required: fail loudly on missing labels, overlapping splits, config mismatches, or a detector reaching for hidden fields.
- Prefer readable over clever. Comment the why, and cite the paper equation or official behaviour being implemented. If 200 lines could be 50 without losing clarity, rewrite.

## 3. Surgical changes

**Touch only what you must. Clean up only your own mess.**

- Don't improve adjacent code, comments or formatting. Match existing style.
- Don't refactor what isn't broken. Mention unrelated dead code; don't delete it.
- Remove imports and functions that **your** changes made unused.
- Keep defaults unchanged: add options whose default is the old behaviour. The official-style prompts in `mas/prompts.py` must stay byte-identical (a test guards this).
- Every changed line should trace to the request.

## 4. Goal-driven execution

**Define success criteria. Loop until verified.**

- Turn tasks into checks: write the test first, then make it pass. For a bug, write a test that reproduces it.
- For research code also verify numerically: compare against a reference where one exists, test equations on tiny hand-computable examples, and dry-run end to end with `MockLLM` and `HashEmbedder` before anything real.
- Never weaken, delete or skip an existing test to get green. Run all four suites before saying you are done: `python tests/test_topology.py`, `test_conversation.py`, `test_detector.py`, `test_audit.py`.
- For multi-step tasks, state a plan:
```
1. [Step] -> verify: [check]
2. [Step] -> verify: [check]
```

## 5. Research integrity (non-negotiable)

- **No label or attacker leakage.** Detectors receive only an `Observation` (`detectors/observable.py`). Never read `attacker_idxes`, `num_attackers`, `system_prompts`, `target_answer`, `correct_answer`, `sample_id` or `density` from inside a detector. Every new detector ships with a tamper test (hidden fields and future rounds must not change its scores).
- **Run `scripts/audit_shortcuts.py` on every dataset** before a detector result counts. If a trivial signal reaches AUROC 0.9 or more, say so.
- Unsupervised detectors train only on attack-free data. Train on CSQA `train`, evaluate on `validation`. Never tune on evaluation data.
- **Never report a number that was not run.** Mock or hash-embedder results are plumbing checks and mean nothing. Report negative and surprising results as they are. Use several seeds and bootstrap intervals over conversations.
- Prompts are reproduced verbatim as data. Do not copy implementation code from external repositories; write it from the paper and cite. The BlindGuard repository stays closed until Phase 6 of `PLAN.md`; XG-Guard has paper only.

## 6. Compute, data and environment safety

- **Never launch vLLM or any large generation on this machine** (GTX 1650 Ti, 4 GB). Generation runs on Kaggle or the cluster. Locally: tests, embeddings, detector training, evaluation, `--mock` dry runs.
- **Never delete or overwrite anything under `data/` or `checkpoints/`.** New experiments write to new directories named after their config. Mock runs must use `--out-dir /tmp/...`. Never run `rm -rf data/raw`.
- Use the project virtualenv: `source .venv/bin/activate`, then `python ...`. Keep `max_tokens` at 1024.

## 7. Gates

Stop at every `[HUMAN GATE]` in `PLAN.md`. Summarize what was built, the exact commands you ran, the results, and open questions, then wait for the user's explain-back note before continuing. Never auto-advance.

---

**These guidelines are working if:** diffs are small and traceable, no result is reported that was not run, no hidden field ever reaches a detector, existing data and tests are untouched, and clarifying questions come before mistakes rather than after.
