# Scripts

This folder contains the cleaned scripts used for the main analyses.

1. `01_build_and_audit_agreement_dataset.py`  
   Builds the controlled agreement dataset and computes per-model behavioural audit files.

2. `02_analyze_behavioral_margins.py`  
   Computes behavioural margins, attractor effects, asymmetry, and behavioural figures.

3. `03_activation_patching_agreement.py`  
   Runs activation patching experiments comparing true-subject and distractor interventions.

4. `04_activation_steering_agreement.py`  
   Builds agreement-control directions and evaluates steering against random/shuffled controls.

5. `05_all_position_steering.py`  
   Runs steering at each token position to compare source-localized vs final-token control.

6. `06_plot_distance_subject_final_ratio.py`  
   Plots subject/final steering ratios across distance buckets from processed summary CSVs.

Some scripts require local model weights, Hugging Face access, and CUDA. The repository includes cleaned result tables and figures so the main findings can be inspected without rerunning all GPU experiments.