# Experiment comparison

Same test set for every row: ASL Citizen official **test signers** (people never seen in training). WLASL test = videos whose landmarks we extracted ourselves with the extension's MediaPipe models (46 clips, noisy). Final model chosen by **validation** top-1 averaged over 3 random seeds (single runs differ by about ±1 point).

| # | Approach | Training data | Params (M) | Val top-1 | **Test top-1** | Test top-5 | Test macro-F1 | Test top-1, 3 seeds | WLASL test top-1 | CPU ms/sign | Selected |
|---|---|---|---|---|---|---|---|---|---|---|---|
| E01 | Most frequent class | ASL Citizen + WLASL | – | 0.408 | 0.387 | – | 0.014 | – | 0.000 | – |  |
| E02 | Logistic regression on clip statistics | ASL Citizen + WLASL | – | 0.665 | 0.596 | – | 0.544 | – | 0.587 | – |  |
| E03 | Random forest on clip statistics | ASL Citizen + WLASL | – | 0.621 | 0.598 | – | 0.511 | – | 0.609 | – |  |
| E04 | Own MLP, frame features pooled (no time order) | ASL Citizen + WLASL | 0.31 | 0.871 | 0.835 | 0.979 | 0.837 | – | 0.826 | 4.2 |  |
| E05 | Own bidirectional GRU (2 layers) | ASL Citizen + WLASL | 0.63 | 0.897 | 0.826 | 0.979 | 0.829 | – | 0.826 | 29.9 |  |
| E06 | Own Conv1D+Transformer, NO augmentation | ASL Citizen + WLASL | 1.63 | 0.835 | 0.820 | 0.952 | 0.821 | – | 0.826 | 15.4 |  |
| E07 | Own Conv1D+Transformer, augmentation | ASL Citizen only | 1.63 | 0.912 | 0.863 | 0.970 | 0.867 | – | 0.717 | 14.8 |  |
| E08 | Own Conv1D+Transformer, augmentation | ASL Citizen + WLASL | 1.63 | 0.890 | 0.859 | 0.973 | 0.864 | 0.855 ± 0.008 | 0.783 | 16.5 |  |
| E09 | E08 without face landmarks (faster in browser) | ASL Citizen + WLASL | 1.63 | 0.908 | 0.867 | 0.967 | 0.880 | 0.859 ± 0.009 | 0.826 | 14.2 |  |
| E10 | E08 smaller: dim 128, 1 stage | ASL Citizen + WLASL | 0.41 | 0.875 | 0.845 | 0.967 | 0.850 | – | 0.804 | 6.5 |  |
| E11 | E08 larger: dim 256, 3 stages | ASL Citizen + WLASL | 4.17 | 0.890 | 0.865 | 0.971 | 0.877 | – | 0.826 | 24.9 |  |
| E12 | **E09 pretrained on 1,043 other signs, then fine-tuned** | + pretraining set | 1.63 | 0.923 | **0.916** | 0.984 | 0.918 | 0.910 ± 0.005 | 0.870 | 12.8 | ✔ |
