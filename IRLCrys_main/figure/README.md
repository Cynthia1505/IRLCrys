# IRLCrys paper reproducibility

The [figure index](figure-index.json) lists the 17 manuscript figures, their experiment and analysis scripts, the required records, and whether the plotted values are observed or illustrative. Script filenames in the index refer to the project's [experiments directory](../experiments/). Record paths are relative to the project root.

| Directory | Contents |
| --- | --- |
| [1](experiments/1) | Main PMR, paired differences, and retention and rescue of raw hits |
| [2](experiments/2) | Correction call budgets and the mean number of actual calls |
| [3](experiments/3) | DFT, CHGNet proxy stability, and refinement timing |
| [supple](experiments/supple) | Training-state distributions, preparation time, generalization, correction mechanism, overlap, tolerances, random seeds, and trigger thresholds |

Follow the [project README](../README.md) for training, inference, and archive extraction. The [checkpoint inventory](checkpoints/inventory.csv) lists the expected checkpoint files. The five main experiment groups are packaged in `group_01-05.zip`.

To export a figure, put the source PDFs named in its `export.tex` beside that file. The MP-20 overlap heatmap instead reads the CSV listed in its index entry directly from `runs/`. These export inputs are supplied separately from the export scripts. From the project root, run:

```bash
python figure/render_figures.py ./rendered-figures --figure '2/average number of calls.pdf'
```

Run without `--figure` once the inputs for all figures are in place. PDF export requires pdfLaTeX or LuaLaTeX for the TeX entries and Matplotlib with NumPy for the overlap heatmap.
