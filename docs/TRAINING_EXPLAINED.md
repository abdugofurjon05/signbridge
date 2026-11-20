# How training works (plain language, for the Q&A)

```
public data + our recordings → landmarks (dots) → cleaning → index.csv (with splits)
   → pretraining on 1,043 other signs → fine-tuning on our 41 labels → best model → ONNX → Chrome
```

1. **Get landmarks.**
   - *ASL Citizen* (Deaf / hard-of-hearing signers): landmarks already extracted with MediaPipe
     Holistic; `download_aslcitizen.py` downloads only our signs and converts each file to our layout.
   - *WLASL* and *our own recordings* are videos: `extract_videos.py` runs **our** extraction with the
     same MediaPipe Tasks models the extension uses (hand + pose + face landmarkers).
   - We keep **79 points per frame**: 21 per hand, 7 upper-body points, 30 lip and eyebrow points.
     Missing points are stored as NaN. The model never sees pixels, so background, lighting and skin
     colour cannot confuse it, and the model stays tiny.
   - x is multiplied by width/height so x and y have the same unit (image height). Otherwise a 16:9
     video and a 4:3 webcam would stretch hand shapes differently.
2. **Clean** (`build_index.py`). Drops clips that are too short, have almost no hand frames, have no
   shoulders (no body reference) or broken coordinates; counts are written to `data/clean_report.json`.
3. **Split by person.** ASL Citizen's official split puts different *people* in train / val / test.
   We train on train, pick the best epoch on val, and report test: **people the model never saw**.
   That is the honest number for a new user. (A random split would mix the same person into training
   and testing and look much better than reality.)
4. **`_none` class.** 800 *other* ASL signs (one clip each, synonyms of our words removed) teach the
   model to answer "not one of my words" instead of forcing a guess.
5. **Prepare each clip, fresh every epoch:** trim frames without hands; augmentation (mirror = left-handed
   signer, rotate ±15°, scale, stretch, shift, crop in time, drop frames, jitter, sometimes hide the face
   or one hand); resample to exactly 48 frames.
6. **Normalise inside the model** (so Chrome does exactly the same): centre on the shoulders, divide by
   shoulder width (distance to camera doesn't matter); add velocities; add hand shape relative to the
   wrist; add flags "left hand / right hand / face found". → 403 numbers per frame, a clip = 48 × 403.
7. **The model** (`SignConvTransformer`, written by us in PyTorch):
   linear layer to 192 numbers per frame → 3 depthwise temporal **convolution** blocks (short movements)
   → 1 **self-attention** block (relations across the whole sign; attention is written by hand) →
   repeated twice → average over time → 41 scores → softmax = probabilities.
8. **Loss and learning.** Cross-entropy with label smoothing (no over-confidence); AdamW optimizer,
   learning rate warm-up then cosine decay, gradient clipping; batches of 64.
9. **Pretraining (transfer learning).** First the same model learns **1,043 other ASL signs** (14k clips,
   train-split people only). It learns general hand shapes and movements. Then we replace the last
   layer with a new 41-class layer and fine-tune on our data. The model is still ours and trained from
   scratch; it just starts from a better place than random weights.
10. **Evaluate** every epoch on val; the best epoch is saved to `best.pt`; `report.json` gets test top-1,
    top-5, macro-F1 (each sign counts equally), per-sign accuracy, confusion matrix, size and CPU speed.
11. **Export** (`export_onnx.py`): ONNX file + `sign_config.json` (labels, confidence threshold 0.55,
    whether face points are used). It checks ONNX Runtime gives the same output as PyTorch.
    Live: a sign is accepted if its confidence ≥ threshold and it is not `_none`.

**Metrics**
- *top-1*: share of clips where the first guess is right. *top-5*: right answer among the first 5.
- *macro-F1*: F1 per sign, averaged, so the big `_none` class cannot hide weak signs.
- The majority baseline (always `_none`) gets a high top-1 but macro-F1 ≈ 0.01: that is why we report both.

| What you see in training | Meaning | Fix |
|---|---|---|
| val top1 ≈ 0.02–0.05 | learns nothing (1/41 = random) | check labels/folders, hands detected? |
| train acc ≫ val acc | over-fitting (memorising people) | more people, more augmentation, smaller model |
| one sign always wrong | bad/few clips or a look-alike sign | see `top_confusions`, record more of it |
