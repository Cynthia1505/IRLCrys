# Checkpoints

Extract `checkpoint.zip` in the project root as described in the [project README](../../README.md). The archive includes stage-one generation adapters, stage-two correction adapters, diffusion and Flow checkpoints, and training logs. [inventory.csv](inventory.csv) lists the recorded paths and file sizes.

Use `checkpoint/diffusion/best.pt` for inference and `checkpoint/diffusion/best.latest.pt` to resume training. The Llama 4 Scout run is documented in the logs.
