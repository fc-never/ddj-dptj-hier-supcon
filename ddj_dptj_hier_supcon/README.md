# DDJ/DPTJ Hierarchical SupCon Experiment

This folder contains an independent experiment for the matched DDJ/DPTJ Pure-Mix dataset.

## Files

- `hier_supcon_ddj_dptj.py`: training, evaluation, plotting, and CSV summary script.
- `test_hier_supcon.py`: lightweight tests for label mapping, supervised contrastive loss, and model output shapes.
- `smoke_results/`: one-epoch small-sample verification output.

## Quick Test

```powershell
python test_hier_supcon.py
```

## Smoke Training

```powershell
python hier_supcon_ddj_dptj.py --epochs 1 --batch-size 8 --image-size 64 --max-train 32 --max-test 32 --out-dir smoke_results
```

## Full Training

```powershell
python hier_supcon_ddj_dptj.py --epochs 25 --batch-size 32 --image-size 224 --out-dir results
```

The script reads the default dataset from:

```text
D:/毕业设计/matlab/Dataset_DDJ_DPTJ_PureMix_Matched
```

Outputs include:

- `hier_supcon_best.pth`
- `hier_supcon_summary.csv`
- `learning_curve.csv`
- `learning_curve.png`
- `class_head_confusion.png`
- `hier_combined_confusion.png`

CodeRabbit review branch prepared.
