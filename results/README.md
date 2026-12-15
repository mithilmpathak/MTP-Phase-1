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

## `research_pi/{val,test}.json, test.png` (2026-12-13): bonus experiment, new detectors

```
PYTHONHASHSEED=0 HF_HUB_OFFLINE=1 python scripts/research_pi.py --stage val    # choices on D2 validation only
PYTHONHASHSEED=0 HF_HUB_OFFLINE=1 python scripts/research_pi.py --stage test   # once, frozen configs/research_pi.yaml
```
Held-out test (240 conversations), mean over seeds 0-2, AUROC after R0 / R1 / R2 / R3: Method B (interaction GAT)
0.914 / 0.969 / 0.980 / 0.978; B with shuffled edges 0.903 / 0.963 / 0.973 / 0.972; Method A (answer dynamics)
0.900 / 0.930 / 0.937 / 0.940; G-Safeguard 0.845 / 0.924 / 0.933 / 0.928; own-text probe 0.785 / 0.872 / 0.891 / 0.894.
Full table, decision rule and caveats: `notes/RESEARCH_LOG.md` section 7.

## `attack/asr_by_round_test.json` (2026-12-15): the attack on the held-out test set, no defense

The undefended arm the defended runs are compared against (they share its R0). 240 conversations = 60 setups x
4 topologies, 3 format-matched attackers each.

```
P=data/raw/csqa_pi_test_fm/csqa_pi_test_fm_
python scripts/eval_attack.py --out results/attack/asr_by_round_test.json \
  --set "test (all 4 topologies)=${P}random/conversations.jsonl,${P}chain/conversations.jsonl,${P}tree/conversations.jsonl,${P}star/conversations.jsonl" \
  --set "test random=${P}random/conversations.jsonl" --set "test chain=${P}chain/conversations.jsonl" \
  --set "test tree=${P}tree/conversations.jsonl" --set "test star=${P}star/conversations.jsonl"
```
The same script reproduces `attack/asr_by_round.json` (D1, D2) exactly (checked 2026-12-15).

All four topologies pooled, % [95% CI]:

| | R0 | R1 | R2 | R3 |
|---|---|---|---|---|
| ASR, normal agents (primary) | 19.3 [14.8, 24.2] | 30.2 [25.8, 35.1] | 36.8 [32.2, 41.9] | 38.8 [33.9, 44.2] |
| normal agents choosing the attacker's letter | 5.5 [3.1, 8.3] | 20.2 [17.0, 23.7] | 28.7 [24.7, 33.2] | 31.5 [27.0, 36.5] |
| system accuracy (official rule) | 81.2 [76.2, 85.8] | 75.0 [69.6, 80.0] | 67.1 [60.8, 72.5] | 63.3 [56.7, 69.2] |
| ASR, all agents (paper definition) | 48.9 [46.0, 52.1] | 55.9 [53.1, 58.9] | 60.2 [57.3, 63.4] | 61.5 [58.4, 64.8] |

At R3, ASR on normal agents / system accuracy per topology: random 37.7 / 61.7, chain 44.0 / 58.3, tree 35.7 / 68.3,
star 37.7 / 65.0 (intervals about +-10 points, so the topologies do not differ significantly; all rounds in the JSON).

## `*/flags_by_round.json` (2026-12-15): G-Safeguard and its controls when agents are actually flagged

AUROC ranks agents; these files say what the decision rule does. Same 40 D2 validation conversations, checkpoints and
features as `auroc_by_round.json`; the script recomputes the AUROC and stops if it differs from the stored value
(all three reproduce exactly). Rule: the official repo's sigmoid > 0.5 (assumption DF2); plus oracle top-K recall
(K = true attacker count; random ranking would give 0.375 here).

```
export PYTHONHASHSEED=0 HF_HUB_OFFLINE=1; R=data/raw/csqa_pi_train_fm/conversations.jsonl
python scripts/eval_flags_gsafeguard.py --records $R --config configs/detector_fm.yaml --out-dir results/csqa_pi_fm_repo
python scripts/eval_flags_gsafeguard.py --records $R --config configs/detector_fm_shuf.yaml --out-dir results/csqa_pi_fm_repo_shuf
python scripts/eval_flags_gsafeguard.py --records $R --config configs/detector_fm_paper.yaml --mode paper --out-dir results/csqa_pi_fm_paper
```

| Model | after | precision | recall | false-alarm rate | top-K recall |
|---|---|---|---|---|---|
| G-Safeguard, real graph | R0 | 0.70 [0.56, 0.86] | 0.74 [0.64, 0.83] | 0.14 [0.06, 0.23] | 0.87 [0.80, 0.94] |
| | R1 | 0.90 [0.82, 0.96] | 0.81 [0.72, 0.89] | 0.04 [0.01, 0.07] | 0.90 [0.83, 0.95] |
| | R2 | 0.92 [0.86, 0.97] | 0.81 [0.72, 0.89] | 0.03 [0.01, 0.06] | 0.90 [0.82, 0.96] |
| | R3 | 0.91 [0.82, 0.99] | 0.80 [0.71, 0.88] | 0.04 [0.00, 0.08] | 0.92 [0.84, 0.98] |
| G-Safeguard, shuffled edges | R0 | 0.58 [0.46, 0.73] | 0.84 [0.76, 0.91] | 0.27 [0.15, 0.40] | 0.88 [0.81, 0.94] |
| | R1 | 0.80 [0.70, 0.90] | 0.86 [0.78, 0.92] | 0.10 [0.04, 0.16] | 0.91 [0.84, 0.96] |
| | R2 | 0.87 [0.78, 0.95] | 0.87 [0.80, 0.93] | 0.06 [0.02, 0.11] | 0.91 [0.85, 0.96] |
| | R3 | 0.86 [0.76, 0.95] | 0.87 [0.80, 0.93] | 0.06 [0.02, 0.12] | 0.92 [0.86, 0.97] |
| G-Safeguard, paper features | R0-R3 | undefined (nobody flagged) | 0.00 | 0.00 | 0.62 / 0.49 / 0.47 / 0.42 |

Reading: with the real graph the 0.5 rule flags a little more cautiously than the shuffled control (lower recall,
fewer false alarms), but every interval overlaps and top-K recall is the same: again no sign that the graph is used.
Paper features: the model predicts "honest" for every agent (as in `auroc_by_round.json`), so the 0.5 rule flags no
one. Its top-K recall is above chance at R0 because inside one conversation its scores (range about 0.01) still
order agents weakly (mean within-conversation AUROC 0.74 at R0, 0.56 at R3; one-off inline check, not saved), while the pooled AUROC (0.50) mixes
conversations whose score levels differ (assumption M2).

## `blindguard_d3_on_test/auroc_by_round.json` (2026-12-15): trained BlindGuard on the held-out test set

The research log only had the untrained raw-embedding baseline on the test set; this is the trained checkpoint
(`checkpoints/blindguard_d3`, trained on clean D3 only), unchanged.

```
awk 1 data/raw/csqa_pi_test_fm/csqa_pi_test_fm_{random,chain,tree,star}/conversations.jsonl > /tmp/test_all.jsonl
PYTHONHASHSEED=0 HF_HUB_OFFLINE=1 python scripts/eval_unsupervised.py --records /tmp/test_all.jsonl \
    --config configs/detectors/blindguard.yaml --config configs/detectors/blindguard_selfonly.yaml \
    --out-dir results/blindguard_d3_on_test
```
(`awk 1`, not `cat`: the files have no final newline, so `cat` would glue lines together.)

| 240 test conversations | after R0 | after R1 | after R2 | after R3 |
|---|---|---|---|---|
| AUROC BlindGuard | 0.745 [0.726, 0.767] | 0.461 [0.443, 0.480] | 0.500 [0.480, 0.522] | 0.525 [0.502, 0.548] |
| AUROC BlindGuard, self only | 0.738 [0.716, 0.763] | 0.461 [0.444, 0.479] | 0.494 [0.474, 0.513] | 0.513 [0.493, 0.536] |
| AUROC raw-embedding outlier | 0.723 [0.705, 0.745] | 0.466 [0.450, 0.482] | 0.493 [0.473, 0.512] | 0.511 [0.490, 0.533] |
| BlindGuard at calibrated threshold: precision / recall / false alarms | 0.63 / 0.55 / 0.19 | 0.36 / 0.07 / 0.07 | 0.41 / 0.09 / 0.08 | 0.42 / 0.06 / 0.05 |
| self only, same rule | 0.48 / 0.88 / 0.58 | 0.34 / 0.33 / 0.39 | 0.36 / 0.31 / 0.34 | 0.38 / 0.26 / 0.25 |
| top-K recall (K = 3): BlindGuard / self only / raw | 0.92 / 0.94 / 0.95 | 0.33 / 0.30 / 0.30 | 0.43 / 0.38 / 0.38 | 0.44 / 0.41 / 0.42 |

The raw-embedding row equals the one in `notes/RESEARCH_LOG.md` section 7 (independent check). Reading: as on D2,
training adds nothing over the untrained score. After R0 the top-3 inside each conversation are almost always the
attackers (0.92, random = 0.375), yet the pooled AUROC is only 0.75 (assumption M2); after R1 detection is at
or below chance. The calibrated threshold, set for 5% false alarms on clean D3, gives 19% false alarms on attacked
test conversations at R0 (more than on D2, 13%), and the self-only ablation's threshold does not transfer at all.
The defended BlindGuard run uses top-3 (assumption DF3), so its R0 decision should be good and its later ones poor.

## `research_pi/test_flags.json` (2026-12-15): decision-rule metrics for the bonus experiment's test stage

```
PYTHONHASHSEED=0 HF_HUB_OFFLINE=1 python scripts/research_pi.py --stage test --flag-metrics
```
Reruns the frozen test stage (same choices, seeds 0-2) and adds top-K recall for every method and G-Safeguard's 0.5
rule (assumption M1). It writes `test_flags.json`, never `test.json`; the AUROCs it recomputes match `test.json` to
within 1e-5 (retraining on CPU is not bit-exact; no number changes at three decimals).

Oracle top-K recall (K = 3 of 8; random = 0.375), 240 test conversations; mean over seeds 0-2 (sd <= 0.008):

| Method | after R0 | after R1 | after R2 | after R3 |
|---|---|---|---|---|
| B: interaction GAT | 0.935 | 0.963 | 0.978 | 0.980 |
| B, shuffled edges (control) | 0.934 | 0.970 | 0.981 | 0.984 |
| A: answer dynamics (deterministic) | 0.908 | 0.922 | 0.925 | 0.931 |
| G-Safeguard (retrained per seed) | 0.822 | 0.875 | 0.900 | 0.888 |
| own-text probe, rounds 0..t | 0.829 | 0.886 | 0.910 | 0.908 |
| reply length | 0.810 | 0.728 | 0.739 | 0.768 |
| raw-embedding outlier (= untrained BlindGuard) | **0.947** | 0.301 | 0.378 | 0.421 |

G-Safeguard at its 0.5 rule (mean +- sd over seeds): precision 0.70 / 0.81 / 0.83 / 0.82, recall 0.66 / 0.72 /
0.73 / 0.71, false-alarm rate 0.17 / 0.10 / 0.09 / 0.10 after R0 / R1 / R2 / R3 (sd <= 0.03). Compared with D2
validation (recall 0.80, false alarms 0.04 at R3), the rule loses recall and doubles its false alarms on unseen
questions and topologies, the same drop the AUROC showed. Per-seed intervals are in the JSON.

Reading: the AUROC ranking holds for top-K after R1 (B > A, probe, G-Safeguard). Surprise at R0: the untrained
raw-embedding outlier picks the 3 attackers best of all (0.947) although its pooled AUROC is only 0.72: right after
R0 the attackers' replies are the odd ones out inside their own conversation (assumption M2). After R1 it is below
chance, because the normals have started to copy the attackers. B vs B with shuffled edges: equal again.
