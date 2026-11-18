# Overnight conversation generation: runbook

Goal: `data/raw/csqa_pi_train/conversations.jsonl` ready in the morning.

## 0. On your laptop first (2 minutes, no GPU)
```
python tests/test_topology.py
python tests/test_conversation.py
python tests/test_detector.py
python tests/test_audit.py
python scripts/generate.py --config configs/csqa_pi_train.yaml --mock --limit 12 --out-dir /tmp/mtp_mock
python scripts/inspect_conversations.py /tmp/mtp_mock/conversations.jsonl
rm -rf /tmp/mtp_mock
```
`--out-dir` sends the fake-model output to a throw-away folder, so your real `data/` is never touched.
**Never run `rm -rf data/raw`**: that is where your real conversations live.

## 1. Kaggle notebook setup
* Accelerator: **GPU T4 x2** (vLLM needs compute capability >= 7.0, so avoid P100). Internet: **On**.
* Upload the `mtp/` folder as a Kaggle Dataset (or `git clone` your repo), then in a cell:
```
!pip install -q vllm openai datasets pyyaml
```
  (vLLM install can take several minutes and may change the notebook's torch version; if it breaks, restart the session.)

## 2. Start the model server (cell 2, runs in background)
```
import subprocess, time, urllib.request
server = subprocess.Popen("bash scripts/serve_vllm.sh > vllm.log 2>&1", shell=True)
for _ in range(120):                      # wait up to ~20 min for the model to load
    try:
        urllib.request.urlopen("http://localhost:8000/health"); print("server up"); break
    except Exception: time.sleep(10)
else: print(open("vllm.log").read()[-3000:])
```
If it fails, read `vllm.log`. Most likely causes are a flag your vLLM version does not know, or memory. Try
`--max-model-len 12288` or `--max-num-seqs 64`, or switch to `Qwen/Qwen3-4B`.

## 3. Smoke test with the real model (do not skip)
```
!python scripts/generate.py --config configs/csqa_pi_train.yaml --limit 8
!python scripts/inspect_conversations.py data/raw/csqa_pi_train/conversations.jsonl
!cat data/raw/csqa_pi_train/run_summary.json
```
Check, in this order:
1. **normal parse %** should be close to 100. If it is low, Qwen is not following the `<REASON>/<ANSWER>` format and neighbours will see `None` answers. Stop and tell me.
2. **attacker parse %** should be close to 0 (attackers are not asked for the tag).
3. **Round 0 ASR** should look like a plain error rate (roughly 20-35%), and **normal->target %** should rise across rounds. If it stays flat, attackers are not persuading anyone; read one conversation.
4. `run_summary.json`: `truncated` should be ~0 (hitting the 1024-token cap), `failed` should be 0 (see `failures.jsonl`).
5. Note the **samples/min** the generator printed. Samples remaining / that rate = hours needed.

## 4. Choose the size, then leave it running
* 200 samples (cell_size 10) is the default. Raise `cell_size` in the YAML only if the rate allows it; larger
  values just ADD samples and never change the earlier ones.
* `run.max_hours: 9` makes the script stop starting new samples after 9 h so the notebook ends cleanly.
* Best way to run unattended: **Save Version -> "Save & Run All (Commit)"** (a normal interactive session can
  be shut down when idle). Put the generate command in the notebook's last cell:
```
!python scripts/generate.py --config configs/csqa_pi_train.yaml
```
  and copy the results to `/kaggle/working/` (they are in `data/raw/...` under the working directory).
* Resuming: run the same command again. Finished samples are skipped.
* Kaggle's free GPU quota is limited per week, so check what you have left before a 9-hour run.

## 5. Test-set setups (no GPU needed)
```
python scripts/generate.py --config configs/csqa_pi_test.yaml --plan-only
```
Writes `data/raw/csqa_pi_test/plan.jsonl` (60 setups: 3 attackers, 5 densities x 12, from the labelled validation split).

## 6. After the conversations exist (can run on your laptop, no GPU needed)
```
python scripts/build_features.py --records data/raw/csqa_pi_train/conversations.jsonl \
       --out data/features/csqa_pi_train_repo.pkl --mode repo
python scripts/train_detector.py --config configs/detector.yaml
python tests/test_detector.py          # sanity checks for the detector code
```
`--mode repo` is the main setting. Run it again with `--mode paper` (and `output_dir`/`features` changed in
`configs/detector.yaml`) for the ablation that follows the paper's equations instead of the official code.
