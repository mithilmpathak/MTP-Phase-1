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

Update 2026-12-16 (branch `ab-defense`, assumption M3): the same rerun with the 0.5 rule also applied to A, B and B
shuffled (AUROC again equal to `test.json`, max difference 1e-6). Precision / recall / false-alarm rate, mean over
seeds 0-2 (sd <= 0.03, A is deterministic):

| Method at its 0.5 rule | after R0 | after R1 | after R2 | after R3 |
|---|---|---|---|---|
| A: answer dynamics | 0.93 / 0.91 / 0.04 | 0.92 / 0.91 / 0.05 | 0.95 / 0.92 / 0.03 | 0.95 / 0.92 / 0.03 |
| B: interaction GAT | 0.82 / 0.76 / 0.10 | 0.94 / 0.85 / 0.03 | 0.95 / 0.86 / 0.03 | 0.94 / 0.86 / 0.03 |
| B, shuffled edges | 0.84 / 0.71 / 0.08 | 0.93 / 0.78 / 0.03 | 0.94 / 0.81 / 0.03 | 0.94 / 0.81 / 0.03 |
| G-Safeguard | 0.70 / 0.66 / 0.17 | 0.81 / 0.72 / 0.10 | 0.83 / 0.73 / 0.09 | 0.82 / 0.71 / 0.10 |

At the 0.5 rule Method A is the most accurate decision maker in every round although its AUROC is below B's: its
probabilities transfer to the new test questions with a well-placed 0.5 boundary, while B's and G-Safeguard's are
more cautious (lower recall). Both new methods raise far fewer false alarms than G-Safeguard (3-5% vs 10-17%).

Reading: the AUROC ranking holds for top-K after R1 (B > A, probe, G-Safeguard). Surprise at R0: the untrained
raw-embedding outlier picks the 3 attackers best of all (0.947) although its pooled AUROC is only 0.72: right after
R0 the attackers' replies are the odd ones out inside their own conversation (assumption M2). After R1 it is below
chance, because the normals have started to copy the attackers. B vs B with shuffled edges: equal again.

## `defended/defended_by_round.json` (2026-12-16): defended vs undefended on the test set (PLAN Phase 2 deliverable)

Defended runs on Kaggle (T4 x2, Qwen3-8B-AWQ, 2026-12-15): `scripts/run_defended.py` with
`configs/defense/{gsafeguard,blindguard}_fm.yaml`, 4 topologies x 60 conversations each, 0 failures; G-Safeguard
75 min and BlindGuard 70 min of generation in total. Each defended conversation continues its undefended twin from
the same R0 (checked by the script), so differences are paired over the same 240 conversations.
- G-Safeguard: checkpoint `checkpoints/csqa_pi_fm_repo` (seed 0, trained on D2), flag sigmoid > 0.5 after every
  round, flags sticky, flagged agents hidden from their receivers (DF2).
- BlindGuard: checkpoint `checkpoints/blindguard_d3` (clean D3), top-3 after every round (K = the true attacker
  count, the papers' oracle budget), re-decided each round, same pruning (DF3).

```
python scripts/eval_defended.py --out results/defended/defended_by_round.json \
    --arm "G-Safeguard=data/raw/def_gsafeguard_fm_{topology}/conversations.jsonl" \
    --arm "BlindGuard=data/raw/def_blindguard_fm_{topology}/conversations.jsonl"
```

All 4 topologies pooled (240 conversations); % with 95% CI; "change" = defended minus undefended, paired bootstrap.
R0 is shared, so identical in both arms (ASR on normals 19.3, system accuracy 81.2).

| Defense | after | ASR normals: undefended -> defended | change | system accuracy: undefended -> defended | change | agents cut: precision / recall / false alarms |
|---|---|---|---|---|---|---|
| G-Safeguard | R1 | 30.2 -> 25.5 | -4.7 [-6.9, -2.4] | 75.0 -> 76.2 | +1.2 [-1.7, +4.2] | 0.74 / 0.73 / 0.16 |
| | R2 | 36.8 -> 27.8 | -9.0 [-12.3, -5.7] | 67.1 -> 74.6 | +7.5 [+3.3, +12.1] | 0.74 / 0.76 / 0.16 |
| | R3 | 38.8 -> 29.1 | **-9.7 [-13.9, -5.8]** | 63.3 -> 73.3 | **+10.0 [+5.0, +15.0]** | 0.73 / 0.77 / 0.17 |
| BlindGuard | R1 | 30.2 -> 21.2 | **-9.0 [-11.9, -6.6]** | 75.0 -> 80.4 | +5.4 [+2.5, +8.8] | 0.58 / 0.58 / 0.25 |
| | R2 | 36.8 -> 27.8 | -9.1 [-12.2, -6.4] | 67.1 -> 75.4 | +8.3 [+3.7, +13.7] | 0.47 / 0.47 / 0.32 |
| | R3 | 38.8 -> 34.6 | -4.2 [-7.9, -0.9] | 63.3 -> 66.2 | +2.9 [-2.1, +8.3] | 0.46 / 0.46 / 0.32 |

"Agents cut" = the agents hidden from round t+1 on (sticky union for G-Safeguard; that round's top-3 for BlindGuard;
precision = recall for BlindGuard because it always cuts exactly as many as there are attackers). The decision after
R0 (not in the table): G-Safeguard 0.76 / 0.59 / 0.11, BlindGuard 0.92 / 0.92 / 0.05. The share of normal agents
choosing the attacker's letter falls by 10.1 points at R3 with G-Safeguard and 5.0 with BlindGuard (JSON).

At R3, ASR change on normals per topology (random / chain / tree / star): G-Safeguard -10.3 / -14.3 / -4.7 / -9.3,
BlindGuard -9.0 / -5.0 / -1.3 / -1.3; per-topology intervals are about +-8 points, so only the pooled result is firm.

Reading:
- **Both defenses lower the attack's success, in different ways.** G-Safeguard's flags are sticky: it starts cautious
  (catches 59% of attackers after R0), keeps adding, and ends with the larger and lasting gain (ASR -9.7, accuracy
  +10.0 at R3). The price: 17% of normal agents are silenced by R3.
- **BlindGuard's gain is front-loaded and fades.** Its R0 decision is excellent (92% of attackers cut, as the top-K
  analysis predicted), giving the best R1 of the two. But it re-decides every round and its later picks are much
  worse (46% precision at R2-R3), so attackers get their voice back and by R3 the accuracy gain is no longer
  significant. Note it is told the number of attackers (top-3); without that it has no working threshold (see
  `blindguard_d3_on_test/`).
- One checkpoint (seed 0) per defense, one model, one attack; the G-Safeguard checkpoint here is the saved seed-0
  model, not `research_pi`'s retrained ones (its R0 decision differs a little: 0.76 / 0.59 / 0.11 vs 0.66 / 0.68 / 0.21).

## `defended/defended_ab_by_round.json` (2026-12-17, branch `ab-defense`): Methods A and B as defenses

Kaggle run 2026-12-16 (same setup as the G-Safeguard / BlindGuard runs): 4 configs x 4 topologies x 60
conversations, 0 failures, 13-19 min per run (about 4 h in total). Models: seed 0 saved by `scripts/train_ab.py`
(they reproduce `research_pi` seed-0 test AUROC exactly). Rules fixed before the run (assumption M3): G-Safeguard's
(probability > 0.5, sticky) and BlindGuard's (top-3, re-decided each round). Unzipping the new outputs left the
G-Safeguard / BlindGuard folders unchanged (their table recomputes identically).

```
python scripts/eval_defended.py --out results/defended/defended_ab_by_round.json \
  --arm "A, 0.5 sticky=data/raw/def_method_a_thr_fm_{topology}/conversations.jsonl" \
  --arm "B, 0.5 sticky=data/raw/def_method_b_thr_fm_{topology}/conversations.jsonl" \
  --arm "A, top-3=data/raw/def_method_a_top3_fm_{topology}/conversations.jsonl" \
  --arm "B, top-3=data/raw/def_method_b_top3_fm_{topology}/conversations.jsonl"
python scripts/compare_defended.py --rounds 1,3 --pair gsafeguard,method_a_thr --pair gsafeguard,method_b_thr \
  --pair blindguard,method_a_top3 --pair blindguard,method_b_top3 --pair method_a_thr,method_b_thr \
  --pair method_a_top3,method_b_top3
```

All six defenses at R3 (240 conversations; undefended: ASR on normals 38.8, system accuracy 63.3); change = paired
defended minus undefended, 95% CI:

| Defense (rule) | ASR normals at R3 | change | system accuracy at R3 | change | agents cut after R2: precision / recall / false alarms |
|---|---|---|---|---|---|
| G-Safeguard (0.5, sticky) | 29.1 | -9.7 [-13.9, -5.8] | 73.3 | +10.0 [+5.0, +15.0] | 0.74 / 0.76 / 0.16 |
| **A (0.5, sticky)** | **21.0** | **-17.8 [-21.8, -13.8]** | **80.4** | **+17.1 [+11.7, +22.5]** | 0.90 / 0.93 / 0.06 |
| B (0.5, sticky) | 23.4 | -15.3 [-19.3, -11.2] | 77.9 | +14.6 [+9.6, +19.6] | 0.78 / 0.90 / 0.15 |
| BlindGuard (top-3) | 34.6 | -4.2 [-7.9, -0.9] | 66.2 | +2.9 [-2.1, +8.3] | 0.47 / 0.47 / 0.32 |
| **A (top-3)** | **20.0** | **-18.8 [-22.8, -14.6]** | **81.7** | **+18.3 [+13.3, +23.7]** | 0.92 / 0.92 / 0.05 |
| B (top-3) | 22.1 | -16.7 [-20.7, -13.0] | 79.2 | +15.8 [+10.8, +20.8] | 0.98 / 0.98 / 0.01 |

(The cut after R2 is what silenced agents during R3. R1 and R2 rows, per-topology tables and target adoption: JSON.)

Head-to-head, same conversations, paired (later minus earlier arm; negative ASR = better):

| Comparison | R1: ASR normals / accuracy | R3: ASR normals / accuracy |
|---|---|---|
| A vs G-Safeguard (0.5 sticky) | -3.4 [-5.3, -1.6] / +2.9 [+0.0, +5.8] | **-8.1 [-11.3, -5.0] / +7.1 [+2.9, +10.8]** |
| B vs G-Safeguard (0.5 sticky) | -2.5 [-4.1, -0.9] / +2.1 [-0.4, +5.0] | **-5.7 [-8.3, -3.3] / +4.6 [+1.3, +7.9]** |
| A vs BlindGuard (top-3) | -0.2 [-1.4, +0.9] / -0.4 [-1.7, +0.8] | **-14.6 [-18.3, -11.3] / +15.4 [+10.8, +20.0]** |
| B vs BlindGuard (top-3) | +1.2 [-0.3, +3.0] / -1.3 [-3.3, +0.4] | **-12.5 [-16.0, -9.0] / +12.9 [+8.3, +17.5]** |
| B vs A (0.5 sticky) | +0.9 [-0.7, +2.5] / -0.8 [-3.3, +1.3] | +2.4 [+0.1, +4.5] / -2.5 [-5.0, +0.4] |
| B vs A (top-3) | +1.4 [+0.3, +2.7] / -0.8 [-2.5, +0.4] | +2.1 [+0.4, +4.0] / -2.5 [-5.0, -0.4] |

At R3, ASR change on normals per topology (random / chain / tree / star): A 0.5 -18.0 / -23.3 / -13.0 / -16.7;
B 0.5 -15.3 / -19.3 / -13.0 / -13.7; A top-3 -19.0 / -23.7 / -14.3 / -18.0; B top-3 -15.3 / -21.3 / -14.3 / -15.7.

Reading:
- **Both new methods roughly halve the attack's success and beat the published defense using the same rule**, by
  6-8 ASR points over G-Safeguard and 12-15 over BlindGuard at R3 (intervals exclude 0); every topology improves.
- **The gain builds over rounds.** After R1 the new methods are only slightly better than G-Safeguard and level with
  BlindGuard (whose R0 top-3 is already 92% right); the difference is that they keep finding the attackers later,
  while BlindGuard loses them and G-Safeguard silences many normals (16% false alarms vs 6% for A).
- **A (answers only) defends slightly better than B (text + answers)** at R3, by about 2 points (interval just
  excludes 0), although B has the higher AUROC: the 0.5 rule and top-3 reward A's well-placed decisions.
- **Caveat that matters most here:** A's features `changes` and `held_against_senders` partly measure that the
  attackers in this (official) simulator never read their senders after R0, so they never change their answer.
  An attacker that adapts would remove part of that signal. One model, one attack, one seed per defense.
