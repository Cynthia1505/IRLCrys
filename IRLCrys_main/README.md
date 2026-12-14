# IRLCrys

IRLCrys generates crystal structures from target composition, space group, formation energy per atom, and band gap. A stage-one language model proposes an initial crystal. A diffusion model refines its fractional coordinates and lattice while preserving atomic species and site order. In the feedback mode, a stage-two language model proposes corrections at intermediate diffusion steps. The controller evaluates each proposal before applying it.

## Data and checkpoints

Download the four archives from the [IRLCrys data deposit on Zenodo](https://doi.org/10.5281/zenodo.25169451).

| Archive | Contents | Expected location after extraction |
| --- | --- | --- |
| `checkpoint.zip` | Trained LoRA adapters, diffusion and Flow checkpoints, training configurations, and logs | `checkpoint/` |
| `group_01-05.zip` | Five main-experiment group directories with proposal, refinement, trajectory, intervention, and evaluation records | `runs/llama31-8b-part1/group_01/` through `group_05/` |
| `mp20-test-cohorts.zip` | The five MP-20 test groups, their reference structures, and their condition tables | `mp20-test-cohorts/` |
| `mp_20.zip` | MP-20 training, validation, and test CSVs | `../mp_20/` |

Place the downloads in the repository root and extract them with the following commands.

```bash
unzip -n checkpoint.zip
mkdir -p runs/llama31-8b-part1
unzip -n group_01-05.zip -d runs/llama31-8b-part1
unzip -n mp20-test-cohorts.zip
unzip -n mp_20.zip -d ..
```

The LoRA adapters require a separate copy of their matching base model. For the Llama experiments, set `MODEL` to a local copy of Meta Llama 3.1 8B Instruct. Compare downloaded archive checksums with those listed on Zenodo before extraction.

## Environment

Use Python 3.11 and install the versions listed in [requirements.txt](requirements.txt). Install the `torch-scatter` wheel that matches your PyTorch and CUDA build. NF4 inference and fine-tuning require a CUDA GPU. Given existing proposals, diffusion-only refinement can run on a CPU.

The property-aware workflow also requires CHGNet, ALIGNN, and their runtime dependencies. Set `IRLCRYS_PROPERTY_DIR` to the directory holding the CHGNet calibration and ALIGNN files. The feedback module uses `chgnet_calibration.json`, `mp_gappbe.zip`, and `mp_gappbe.weights.pt`. Endpoint formation-energy scoring additionally uses `mp_e_form.zip` and `mp_e_form.weights.pt`. [Calibration](experiments/calibrate_energy.py) · [ALIGNN checkpoint preparation](experiments/prepare_alignn.py)

## Inference

Run the following command from the repository root to check the diffusion refiner on one archived proposal.

```bash
python pipeline.py run \
  --proposals runs/llama31-8b-part1/group_01/full/proposals.csv \
  --checkpoint checkpoint/diffusion/best.pt \
  --mode no_intervention --device cpu --steps 200 --limit 1 \
  --output runs/demo-diffusion
```

For property-aware inference, set the two variables in the example to your local model and property directories.

```bash
MODEL=./models/Meta-Llama-3.1-8B-Instruct
export IRLCRYS_PROPERTY_DIR=./properties

CUDA_VISIBLE_DEVICES=0 python pipeline.py run \
  --conditions mp20-test-cohorts/conditions/conditions_01.csv \
  --model "$MODEL" --adapter checkpoint/llama-3.1-8b --nf4 \
  --checkpoint checkpoint/diffusion/best.pt \
  --correction-adapter checkpoint/llama-3.1-8b-stage2/trajectory-adapter \
  --mode feedback_structured --predictor study_properties:feedback \
  --steps 200 --record-every 40 --check-steps 40 80 120 160 \
  --max-interventions 3 --correction-max-tokens 768 \
  --energy-trigger 0.10 --energy-tolerance 0.10 \
  --gap-trigger 0.50 --gap-tolerance 0.30 \
  --limit 1 --output runs/demo-irlcrys
```

For matched comparisons, pass the same proposal CSV to each method using `--proposals`. Feedback mode requires its `conditions_json` column. Each run writes `proposals.csv`, `results.csv`, `trajectory.jsonl`, `interventions.jsonl`, and `run.json`. A trajectory frame at a correction step represents the state after the acceptance decision.

## Training

Stage one fine-tunes the conditional generator and independently trains the diffusion refiner on MP-20. Stage two uses intermediate states from frozen, intervention-free diffusion runs on training proposals. It aligns each state with its training reference CIF and filters candidate pairs using the feedback constraints. The correction adapter continues from the stage-one adapter.

| Stage | Entry point | Input |
| --- | --- | --- |
| Stage-one generator fine-tuning | [llm.py](llm.py) `train` | MP-20 training CSV containing the target conditions and reference CIF |
| Diffusion training | [geometry.py](geometry.py) `train` | MP-20 training CIFs in the training CSV |
| Trajectory collection | [pipeline.py](pipeline.py) `run --mode no_intervention` | Training conditions or proposals and the trained diffusion refiner |
| Stage-two data preparation | [correction_data.py](correction_data.py) | Saved trajectories, training references, and held-out split CSVs |
| Stage-two correction fine-tuning | [llm.py](llm.py) `train-correction` | Stage-one adapter and paired correction JSONL |

The main stage-two checkpoint uses 3,000 retained trajectory pairs. Each pair is encoded in a structure-only format and a structured diagnosis-plus-structure format. The checkpoint archive contains the training configuration files for the released adapters.

## Experiments and figures

The [experiment scripts](experiments/) cover main evaluation, correction and call-budget ablations, efficiency, structural overlap, CHGNet stability, and independent DFT validation. The [figure index](figure/figure-index.json) maps each figure to its experiment and analysis scripts, input records, and provenance. It identifies which panels use observed results and which use illustrative data.

Once a figure's listed inputs are in place, export it with the following command.

```bash
python figure/render_figures.py ./rendered-figures \
  --figure '2/average number of calls.pdf'
```

Figure export uses Matplotlib and NumPy for data-driven plots and pdfLaTeX or LuaLaTeX for vector exports. The four Zenodo archives supply the checkpoints, MP-20 splits, test cohorts, and main experiment records. Some supplementary analyses require additional inputs identified in the figure index, including property models, intermediate training archives, timing records, or DFT outputs. Reproducing DFT calculations also requires Quantum ESPRESSO and the SSSP PBE Efficiency pseudopotentials.

## License

See [LICENSE](LICENSE) for the source code license. Cite the IRLCrys [Zenodo deposit](https://doi.org/10.5281/zenodo.25169451) when using the released archives.
