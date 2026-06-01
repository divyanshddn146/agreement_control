# Agreement Control in Language Models

## One-sentence summary

This project asks where subject–verb agreement information is causally usable inside decoder-only language models, and finds that Phi-2, Llama-3.2-3B, and Qwen2.5-3B implement agreement with strikingly different positional profiles: Phi-2 and Llama are more final-token integrated, while Qwen2.5-3B remains source-localised, including under distance stress.

## Main finding

In the strongest patching comparison, true-subject interventions carry 6.6×–11.0× more causal weight than distractor interventions (plural→singular). Steering and all-position analyses show that this agreement-control signal is causally usable at different positions across models: Phi-2 and Llama-3.2-3B are roughly as effective at the final-prediction token as at the subject token, while in Qwen2.5-3B the same direction is about 3.8× weaker at the final token. This dissociation persists under adverbial-distance stress.

## Models studied

* Phi-2 (32 layers)
* Llama-3.2-3B (28 layers)
* Qwen2.5-3B (36 layers)

## Setup

Controlled template: `The {subject} of the {distractor} in question ___`, with four number conditions SS / SP / PS / PP (subject–distractor number combinations). Main causal verb pair: `is / are` (`be_present`). 400 base items per verb pair, with roughly 390 clean items retained for the main `is/are` analysis after behavioural filtering/intersection.

## Experiments

1. **Behavioural margins** — measure correct-vs-wrong auxiliary logit margin per condition. We quantify plural attraction as SS−SP, singular attraction as PP−PS, and asymmetry as (SS−SP) − (PP−PS).
2. **Activation patching** — patch the donor item's hidden state at the *subject* token vs the *distractor* token of the recipient, and measure the change in `logit(is) − logit(are)` at the final position. Includes self-patch, same-number control, crossed-distractor control, and noise control.
3. **Activation steering** — build a per-layer subject-number direction (mean-difference plural − singular), apply it at the subject / distractor / final position, and measure the auxiliary-logit shift. Compare against shuffled-label and matched-norm random-direction controls. Opposite-sign check at α = −1 vs α = +1.
4. **All-position steering** — sweep the same subject-number direction across every token position of the prompt, producing a per-model positional profile.
5. **Distance stress** — re-run steering with intervening adverbial material between the distractor phrase and the final prediction site, bucketed short / medium / long / extra-long; report the subject/final effect ratio per bucket.
6. **Anchor robustness** — test whether the behavioural agreement regime is specific to the literal phrase `in question`.

## Headline numbers

### Behavioural margins (be_present, `is/are`)

| Model | SS | SP | PS | PP | Plural-attractor | Singular-attractor | Asymmetry |
|-------|---:|---:|---:|---:|---:|---:|---:|
| Phi-2         | 6.19 | 1.94 | 5.09 | 6.68 | 4.25 | 1.59 | **2.66** |
| Llama-3.2-3B  | 5.12 | 2.52 | 3.25 | 5.57 | 2.60 | 2.32 | 0.28 |
| Qwen2.5-3B    | 6.06 | 2.29 | 4.85 | 6.48 | 3.77 | 1.63 | **2.14** |

Phi-2 and Qwen show a strong plural-attractor asymmetry; Llama is near-symmetric.

### Patching: subject vs distractor (signed effect, layers 1+, bootstrap CIs in `tables/`)

| Model | Subj `pl→sg` | Dist `pl→sg` | **Ratio** | Subj `sg→pl` | Dist `sg→pl` | Ratio |
|-------|---:|---:|---:|---:|---:|---:|
| Phi-2         | 4.10 | 0.45 | **9.07×** | 1.98 | 1.28 | 1.54× |
| Llama-3.2-3B  | 3.73 | 0.56 | **6.63×** | 2.21 | 0.84 | 2.63× |
| Qwen2.5-3B    | 6.62 | 0.60 | **11.02×** | 4.33 | 1.43 | 3.03× |

Subject-token patching dominates in every model. Self-patch is 0.0, and noise controls remain small relative to the subject patch.

### Steering: subject-number direction at α = +1 (signed effect on `logit(is) − logit(are)`)

| Model | At subject token | At distractor token | **At final token** |
|-------|---:|---:|---:|
| Phi-2         | 2.85 | 0.36 | **3.22** |
| Llama-3.2-3B  | 3.11 | 0.28 | **3.15** |
| Qwen2.5-3B    | 4.83 | 0.11 | **1.28** |

The opposite-sign check passes in all three models (`alpha_sign_ok = True`). Random and shuffled-label baselines are near zero. The key dissociation is at the **final token**: Phi-2 and Llama keep the full effect; Qwen drops to 27% of its own subject-token effect.

### Distance stress: subject/final effect ratio by intervening-material length

| Model | Short | Medium | Long | Extra-long |
|-------|---:|---:|---:|---:|
| Phi-2         | 0.91 | **0.45** | 0.55 | 0.68 |
| Llama-3.2-3B  | 1.11 | **0.59** | 0.62 | 0.69 |
| Qwen2.5-3B    | 2.56 | **1.48** | 1.78 | 1.90 |

Phi-2 is final-token dominated across all buckets. Llama is slightly source-dominant at short distance but becomes final-token dominated once intervening material is added. Qwen stays above 1 across every bucket, meaning the subject-position intervention remains stronger than the final-position intervention. Anchor-robustness checks confirm that the behavioural agreement regime is not specific to the exact anchor phrase.

## Repository contents

```text
agreement_control/
├── README.md
├── PROJECT_SUMMARY.pdf          (compiled summary with inline figures)
├── PROJECT_SUMMARY.tex
├── figures/                     10 main result figures
│   ├── fig1_behavioral_margins.png
│   ├── fig2_attractor_asymmetry.png
│   ├── fig3_patching_phi2.png
│   ├── fig4_patching_llama32_3b.png
│   ├── fig5_patching_qwen25_3b.png
│   ├── fig6_steering_controls_phi2.png
│   ├── fig7_steering_controls_llama32_3b.png
│   ├── fig8_steering_controls_qwen25_3b.png
│   ├── fig9_all_position_comparison.png
│   └── fig10_distance_subject_final_ratio.png
├── tables/                      bootstrap summaries, dataset audits, position profiles
└── scripts/                     six numbered analysis scripts
    ├── 01_build_and_audit_agreement_dataset.py
    ├── 02_analyze_behavioral_margins.py
    ├── 03_activation_patching_agreement.py
    ├── 04_activation_steering_agreement.py
    ├── 05_all_position_steering.py
    └── 06_plot_distance_subject_final_ratio.py
```

## Reproduction

The scripts are numbered by analysis stage. Scripts 01–05 reproduce the main dataset, behavioural, patching, steering, and all-position analyses. Script 06 reproduces the distance-ratio figure from the processed distance-steering CSVs included in `tables/`.

```bash
python scripts/01_build_and_audit_agreement_dataset.py   # builds the dataset, audits per model (GPU)
python scripts/02_analyze_behavioral_margins.py          # margin tables + fig1, fig2 (CPU)
python scripts/03_activation_patching_agreement.py       # patching (GPU)
python scripts/04_activation_steering_agreement.py       # steering (GPU)
python scripts/05_all_position_steering.py               # position profiles (GPU)
python scripts/06_plot_distance_subject_final_ratio.py   # fig10 (CPU, from CSVs)
```

The included `tables/` directory contains the processed CSV summaries used by every figure, so the analysis numbers above can be verified without rerunning the model experiments.

### Note on the distance-stress experiment

The distance-stress dataset construction and steering pipeline are *not* included in this cleaned artifact — those scripts are still in a messier working state. What this repo ships for that experiment is the processed result CSV (`tables/distance_subject_final_ratio.csv`) and the plotting script (`scripts/06_plot_distance_subject_final_ratio.py`) that regenerates `fig10` from it. The headline distance numbers reported above can be verified directly from that CSV.

## Next steps

The next step is to move from token-level causal profiles to a more circuit-level account. I would identify which attention heads or MLP components route the agreement-control signal from the subject token to the final token in Phi-2 and Llama, and test whether Qwen uses a different routing mechanism. I would also extend the dataset beyond the "X of Y" attractor construction to relative clauses and more naturalistic agreement settings, while keeping the same causal interventions fixed.

## Limitations

The project uses controlled fill-in-the-blank templates to isolate agreement-relevant variables; naturalistic agreement in long context is not tested. Three models in the 3B-scale range are studied, so the Phi-2/Llama versus Qwen split is suggestive of architectural or training differences but should not be read as a definitive scaling claim. The distance result is a diagnostic of positional robustness, not a proof of a specific positional-encoding mechanism.