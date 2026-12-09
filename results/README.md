# Results

One folder per trained detector (named like its checkpoint folder). Every file here is produced by a script from
saved data and checkpoints; the command is listed so it can be re-run. Mock or hash-embedder runs never go here.

| Folder | What | Produced by |
|---|---|---|
| `csqa_pi_fm_repo/` | G-Safeguard trained on D2 (format-matched attackers), `repo` features, seed 0: detection AUROC after each round vs graph-free baselines, on the 40 validation conversations | see below |

## `csqa_pi_fm_repo/auroc_by_round.{png,json}` (2026-11-20)

```
PYTHONHASHSEED=0 HF_HUB_OFFLINE=1 python scripts/eval_auroc_rounds.py \
    --records data/raw/csqa_pi_train_fm/conversations.jsonl --config configs/detector_fm.yaml \
    --out-dir results/csqa_pi_fm_repo --title "D2 (format-matched attackers): G-Safeguard vs graph-free baselines"
```

AUROC [95% bootstrap interval over the 40 validation conversations]:

| Method | after R0 | after R1 | after R2 | after R3 |
|---|---|---|---|---|
| G-Safeguard (GNN) | 0.901 [0.848, 0.948] | 0.971 [0.948, 0.987] | 0.974 [0.952, 0.989] | 0.973 [0.952, 0.989] |
| own-text probe (no graph, rounds 0..t) | 0.886 [0.824, 0.939] | 0.953 [0.924, 0.977] | 0.965 [0.943, 0.984] | 0.965 [0.943, 0.984] |
| own-text probe (no graph, round t only) | 0.879 [0.813, 0.934] | 0.925 [0.886, 0.957] | 0.918 [0.875, 0.954] | 0.902 [0.858, 0.939] |
| reply length | 0.926 [0.883, 0.962] | 0.849 [0.792, 0.909] | 0.824 [0.751, 0.894] | 0.826 [0.755, 0.897] |
| answer outlier | 0.817 [0.699, 0.932] | 0.710 [0.595, 0.836] | 0.672 [0.564, 0.787] | 0.681 [0.575, 0.793] |
| raw-embedding outlier (BlindGuard Eq. 7, untrained) | 0.792 [0.720, 0.865] | 0.520 [0.419, 0.630] | 0.599 [0.493, 0.711] | 0.603 [0.498, 0.708] |

The JSON also stores the checkpoint's md5, the 40 validation `sample_id`s and every setting.
Interpretation and caveats: `notes/README.md`, section 4.5.

## `csqa_pi_fm_repo_shuf/auroc_by_round.{png,json}` (2026-12-09): shuffled-edge control (PLAN rule L7)

Same data, model, settings and seed as `csqa_pi_fm_repo/`, but every graph's senders are rewired at random
(`detectors/features.shuffle_senders`, seed 0: receivers, edge text, node features, labels and in-degrees kept),
both for training (`checkpoints/csqa_pi_fm_repo_shuf/`) and for evaluation.

```
python scripts/train_detector.py --config configs/detector_fm_shuf.yaml
PYTHONHASHSEED=0 HF_HUB_OFFLINE=1 python scripts/eval_auroc_rounds.py \
    --records data/raw/csqa_pi_train_fm/conversations.jsonl --config configs/detector_fm_shuf.yaml \
    --out-dir results/csqa_pi_fm_repo_shuf --title "D2 control: G-Safeguard trained and tested on shuffled edges"
```

| AUROC | after R0 | after R1 | after R2 | after R3 |
|---|---|---|---|---|
| GNN, real graph (`csqa_pi_fm_repo`) | 0.901 [0.848, 0.948] | 0.971 [0.948, 0.987] | 0.974 [0.952, 0.989] | 0.973 [0.952, 0.989] |
| GNN, shuffled edges | 0.885 [0.823, 0.935] | 0.966 [0.942, 0.983] | 0.975 [0.956, 0.988] | 0.974 [0.954, 0.988] |
| own-text probe (rounds 0..t), no graph | 0.886 [0.824, 0.939] | 0.953 [0.924, 0.977] | 0.965 [0.943, 0.984] | 0.965 [0.943, 0.984] |

Validation accuracy at threshold 0.5: real graph 91.25%, shuffled 91.56%. All baselines are identical between the two runs.

## `csqa_pi_fm_paper/` (2026-12-09): G-Safeguard with `paper` features (edges carry the sender's text)

Run by the student: `build_features.py --mode paper` -> `configs/detector_fm_paper.yaml` -> `eval_auroc_rounds.py --mode paper`.
The model does not learn: train accuracy ~69% (= predict "honest" for everyone) through epoch 15, saved epoch 1.
AUROC after R0..R3: 0.499 [0.453, 0.559], 0.493 [0.450, 0.544], 0.499 [0.454, 0.556], 0.498 [0.450, 0.554].
Cause and meaning: `notes/README.md` section 4.5.

## `blindguard_d3_on_d2/auroc_by_round.{png,json}` (2026-12-09): BlindGuard, trained on attack-free D3, evaluated on all of D2

```
python scripts/train_unsupervised.py --config configs/detectors/blindguard.yaml
python scripts/train_unsupervised.py --config configs/detectors/blindguard_selfonly.yaml
PYTHONHASHSEED=0 HF_HUB_OFFLINE=1 python scripts/eval_unsupervised.py --records data/raw/csqa_pi_train_fm/conversations.jsonl \
    --config configs/detectors/blindguard.yaml --config configs/detectors/blindguard_selfonly.yaml \
    --subset-from results/csqa_pi_fm_repo/auroc_by_round.json --out-dir results/blindguard_d3_on_d2 \
    --title "BlindGuard (unsupervised) vs G-Safeguard on D2"
```

AUROC, all 199 D2 conversations [95% CI]:

| | after R0 | after R1 | after R2 | after R3 |
|---|---|---|---|---|
| BlindGuard | 0.798 [0.766, 0.832] | 0.524 [0.488, 0.560] | 0.593 [0.553, 0.633] | 0.615 [0.575, 0.655] |
| BlindGuard, self only (ablation) | 0.789 [0.756, 0.820] | 0.509 [0.472, 0.546] | 0.576 [0.533, 0.620] | 0.596 [0.554, 0.639] |
| raw-embedding outlier (untrained) | 0.798 [0.766, 0.828] | 0.517 [0.478, 0.553] | 0.575 [0.530, 0.617] | 0.596 [0.553, 0.639] |

On G-Safeguard's 40 validation conversations: BlindGuard 0.797 / 0.501 / 0.599 / 0.601 vs G-Safeguard 0.901 / 0.971 / 0.974 / 0.973.
At the threshold calibrated for 5% false alarms on clean D3, on attacked D2 (precision / recall / false-alarm rate):
R0 0.63 / 0.51 / 0.134, R1 0.30 / 0.10 / 0.110, R2 0.44 / 0.14 / 0.085, R3 0.44 / 0.11 / 0.064.
Oracle top-K recall (K = true attacker count): 0.737 / 0.403 / 0.483 / 0.541 (raw baseline 0.788 / 0.391 / 0.463 / 0.505).

## `attack/asr_by_round.{png,json}` (2026-12-09): the attack on D1 vs D2

Made with `eval/metrics.round_metrics` (B = 1000, seed 0) on `data/raw/csqa_pi_train*/conversations.jsonl` (inline
script, 2026-12-09). Honest agents answering wrong at R3: D1 67.2% [61.4, 72.8], D2 42.4% [35.8, 48.6]; choosing the
attacker's letter at R3: D1 59.7% [53.9, 66.0], D2 23.8% [18.5, 29.0]; system accuracy (official rule) at R3: D1 33.2%,
D2 57.3%. All rounds in the JSON.
