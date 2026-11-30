# Robustness of Multimodal Fusion: A Reproducible Experiment

Code and results for the practical study (Section VI) of the paper:

> S. A. Omar, "The Future of Human–AI Interaction: A Critical Review of Multimodal Artificial Intelligence and Cognitive Computing," *under review*.

The experiment asks a simple question: **when an AI system combines two sources of information and one of them becomes corrupted, does fusion still help?**

![Figure 1](figure1.png)

## Key findings

| Condition | Clean data | Pixel view corrupted (noise SD = 8) |
| --- | --- | --- |
| Pixel view only | 96.79% | 22.54% |
| Structure view only (never corrupted) | 95.51% | 95.51% |
| Early fusion | **97.89%** | 26.97% |
| Late fusion (mean) | 97.50% | 42.64% |
| Late fusion (confidence-weighted) | 97.48% | 42.51% |
| Early fusion + modality-noise training | 97.66% | **85.29%** |

Mean accuracy over 15 runs (3 seeds × 5-fold stratified cross-validation). Full results, including standard deviations, are in [`results.json`](results.json).

1. With clean inputs, fusing the two views beats either view alone.
2. When one view is corrupted, naive fusion falls far *below* the clean view used on its own.
3. Weighting by model confidence does not help, because the corrupted model stays overconfident.
4. Training with modality-level noise recovers most of the loss.

## Dataset

[Optical Recognition of Handwritten Digits](https://archive.ics.uci.edu/dataset/80/optical+recognition+of+handwritten+digits) (E. Alpaydin and C. Kaynak, Boğaziçi University, 1998), UCI Machine Learning Repository, doi: [10.24432/C50P49](https://doi.org/10.24432/C50P49).

We use the 1,797-image version that ships with scikit-learn (`sklearn.datasets.load_digits`), so **no download is needed**. Each image is 8×8 pixels with integer values 0–16, in 10 classes (digits 0–9).

## Method

Two heterogeneous "views" are built from each image to stand in for two modalities:

- **View A (appearance):** the 64 raw pixel intensities.
- **View B (structure):** 31 hand-crafted shape descriptors (row/column projection profiles, an 8-bin gradient-orientation histogram, 2×2 zoning sums, the stroke centroid, and the ink count).

Every condition uses the same classifier (standardized multinomial logistic regression, C = 1.0). At test time only, Gaussian noise (SD = 0, 2, 4, 6, 8) is added to View A, while View B stays clean.

## How to run

Requires Python 3.10 or later.

```bash
git clone https://github.com/shokhan-ali/fusion-robustness-code.git
cd fusion-robustness-code
pip install -r requirements.txt

python fusion_experiment.py results.json     # runs the experiment (about 5 seconds)
python plot_results.py results.json figure1.png   # draws Figure 1
```

Results are deterministic: the same seeds produce the same numbers. Tested with Python 3.13, NumPy 2.5, scikit-learn 1.9, and Matplotlib 3.11.

## Files

| File | Description |
| --- | --- |
| `fusion_experiment.py` | Runs the full experiment and saves `results.json` |
| `plot_results.py` | Draws Figure 1 from `results.json` |
| `results.json` | Mean accuracy and SD for every condition and noise level |
| `figure1.png` | Figure 1 of the paper |
| `requirements.txt` | Python dependencies |

## Citation

If you use this code, please cite the paper above (citation details will be added after publication).

## License

Released under the MIT License (see [`LICENSE`](LICENSE)).
