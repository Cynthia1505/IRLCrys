# Llama 3.1 8B shared study

The validation cohort is 100 randomly sampled MP-20 validation IDs with five
shared stage-one proposals each. After validation, the runner uses 500 held-out
test IDs and 20 proposals per ID. Checkpoints are the selected Llama 3.1 8B
adapter and the fully trained shared diffusion checkpoint. All methods reuse
the same proposal CSV for a split.

The adapted FlowLLM is trained separately by `run_flowllm_training.sh`. The
frozen stage-one LLM generates one proposal for each of the 27,136 MP-20
training IDs. Proposals are paired with reference CIFs by material ID. Failed
CIFs and pairs with different element counts are recorded in `training/pairs.csv`
within the Flow run directory. The checkpoint with the lowest flow-matching
loss on a fixed 300-target validation cohort is saved to
`checkpoint/flowllm/llama-3.1-8b/best.pt` and reused for every test group.

Both correction adapters start from the same stage-one adapter and use matched
trajectory and synthetic rows. Chosen settings include 200 solver updates, check points every 40 steps,
and at most three LLM calls. Diffusion and Flow updates can have different
per-step costs. Actual candidate-level diffusion time and intervention counts
are retained. Initial and refined CIFs are matched by target and sample ID.

Basic 1 uses reduced composition. Basic 2 adds space group (symprec 0.2 Å).
Single adds formation energy within 0.1 eV/atom. Complex adds the band gap
within 0.3 eV. All attempts contribute to the denominator. Unknown model
predictions are reported separately and the corresponding rate is a lower
bound. Paired gains and losses count known transitions. Confidence intervals
resample target IDs instead of treating candidates as independent.

The feedback energy is CHGNet 0.3.0 with composition offsets fitted only on
the training split. The scored formation energy uses the separate ALIGNN
Materials Project formation checkpoint (Figshare file 31458811). Feedback and
evaluation share the ALIGNN PBE gap checkpoint (file 31458814), so the gap
comparison is predictor-based and has correlated error. Neither property score
is an independent DFT calculation. The original paper's table used CHGNet
formation energy; the explicit separate scorer is a revised evaluation choice.

Outputs are written to `runs/llama31-8b-study`. The full validation and test
reports contain `summary.json`, `candidates.csv`, `pmr.png`, and `pmr.pdf`.
The initial snapshot uses the first 16 selected validation targets and is
stored separately from full validation.
