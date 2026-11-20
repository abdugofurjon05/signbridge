# SignBridge: real-time ASL ⇄ text captions for video calls

**Course:** Artificial Intelligence [202602-SOC4040], Inha University in Tashkent, Fall 2026
**Team:** [NAME 1, ID] · [NAME 2, ID] · [NAME 3, ID]
**Code:** GitHub repository (README explains installation and the demo)

## 1. Problem

Video calls assume that everyone can speak and hear. Meet and Zoom caption *speech*, but nothing turns
*sign language* into text, so a deaf person who signs needs a human interpreter (expensive, rarely available)
or must type in the chat (slow). SignBridge closes the gap in both directions: the deaf user's signs become
text that the hearing person reads inside the video, and the hearing person's speech becomes subtitles for
the deaf user. It is a Chrome extension that runs entirely on the user's laptop (no server, no cost, private).

**Scope.** Isolated-sign recognition of 40 American Sign Language (ASL) signs that are useful in a call
(greetings, answers, conversation control, questions, people/time/work words) plus a `_none` class for
movements that are not one of our signs. The signer lowers their hands between signs.

**AI tasks.** (1) Sign recognition: multi-class classification of variable-length landmark sequences,
trained by us. (2) Speech recognition: pretrained Whisper (reused). (3) Gloss → sentence: Chrome's on-device
Gemini Nano when available, otherwise our rule-based builder.

## 2. System design

| Decision | Reason |
|---|---|
| Webcam instead of screen capture | Full-quality 20–30 fps video of exactly the signer; screen capture gives a small, compressed tile mixed with others and records private screen content. |
| Landmarks instead of pixels | MediaPipe gives 79 points per frame (21 per hand, 7 upper body, 30 lips/eyebrows). The model becomes independent of background, lighting and skin colour, and small enough for real time in the browser. |
| Captions drawn into the outgoing camera video | Only the deaf user installs the extension; the hearing person sees the text in the video tile. |
| Meeting-tab audio for speech | Contains only the other participants' voices. |

Pipeline (sign direction): webcam → MediaPipe hand/pose/face landmarkers → **segmenter** (a sign starts
when hands appear and ends 0.35 s after they drop) → resample to 48 frames → **our ONNX model**
(normalisation is inside the model) → word if confidence ≥ 0.55 and not `_none` → after 2 s without
signs, words → sentence → drawn into the camera video and shown in the overlay.

## 3. Data

| Source | What | Clips | Built by us |
|---|---|---|---|
| ASL Citizen (Microsoft Research 2023; 52 Deaf / hard-of-hearing signers) | MediaPipe Holistic landmarks of our 40 signs + 800 other signs as `_none` | 2,137 | sign → label mapping, `_none` design, conversion to our layout |
| WLASL (Li et al. 2020; ~100 signers, web videos) | raw videos of 38 of our signs | 325 | **landmark extraction with our pipeline** (same models as the extension) |
| ASL Citizen, other signs | 1,043 signs, training-split signers only, for pretraining | 14,310 | selection, conversion, pretraining |
| Our own recordings | `record.py` → `extract_videos.py` | [ADD after recording] | recording protocol, recording tool |

**Splits.** ASL Citizen's official split is *signer-independent*: train, validation and test contain
different people. We train on train, choose the best epoch and model on validation, and report on test
(people never seen in training). WLASL test videos are a second test set produced by our own extraction.

**Cleaning and preparation** (`build_index.py`, `data/clean_report.json`): clips with < 8 frames, < 4 frames
with a visible hand, missing shoulders in > 50 % of frames, or broken coordinates are removed (4 of 2,462 clips removed; 2,458 kept: 1,267 train, 272 val, 873 test, 46 WLASL test).
Coordinates are made aspect-correct (x × width/height) because the datasets mix 4:3 and 16:9 video; without it
hand shapes are stretched differently than in the user's webcam. Each clip is trimmed to the frames with
hands, resampled to 48 frames, and normalised inside the model (centred on the shoulders, scaled by shoulder
width, plus velocities, wrist-relative hand shape and presence flags; 403 features per frame).
Figures: `results/prep_before_after.png`, `results/augmentation.png`, `results/data_per_label.png`.

**Augmentation** (training only): mirror (left-handed signers), rotation ±15°, scale/aspect, shift, temporal
crop, frame drop, jitter, randomly hidden face or hand (simulates detector failures).

## 4. Models

All neural models are written and trained by us in PyTorch; normalisation is part of the model so the
exported ONNX file behaves identically in Chrome.

- **Baselines:** most frequent class; logistic regression and random forest (scikit-learn) on clip statistics
  (mean/std/min/max over time of our per-frame features).
- **MLP:** per-frame MLP, mean+max pooling over time (ignores order).
- **BiGRU:** 2-layer bidirectional GRU.
- **Conv1D + Transformer (main):** linear projection to 192 dims + learned positions → 2 stages of
  (3 depthwise temporal convolution blocks + 1 self-attention block, attention implemented by hand) →
  mean over time → 41 classes. 1.63 M parameters.
- **Pretraining + fine-tuning:** the main model is first trained on 1,043 other ASL signs (14k clips),
  then the classifier is replaced and the whole network fine-tuned on our 41 labels.

Training: AdamW (lr 1e-3, weight decay 0.05), warm-up + cosine schedule, label smoothing 0.1, batch 64,
120 epochs, gradient clipping; best epoch by validation top-1. One run takes 2–4 min on an RTX 4050 laptop GPU.

## 5. Experiments and results

Metrics: top-1 and top-5 accuracy, and macro-F1 (each sign weighs the same, so the large `_none` class cannot
hide weak signs). Same test set (ASL Citizen test signers) for every row.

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

**Findings**
1. **Learning beats hand-made statistics.** Our smallest neural model (MLP, 0.835) is 24 points above the
   random forest on clip statistics (0.598): learned per-frame features matter more than the classifier.
2. **Temporal modelling helps a little; the Conv1D+Transformer is the best from-scratch model**
   (0.855 ± 0.008 over 3 seeds vs GRU 0.826 / MLP 0.835), and it is 2× faster on CPU than the GRU.
3. **Augmentation +4 points** (E06 0.820 → E08 0.859): with ~20 training clips per sign, the mirror,
   rotation, scale and time changes are essential.
4. **Data version, adding WLASL extracted by our pipeline** (E07 → E08): no change on ASL Citizen test
   (0.863 vs 0.859) but **+7 points on WLASL test (0.717 → 0.783)**, i.e. on landmarks produced exactly
   like in the extension. We keep WLASL because the extension's input looks like WLASL, not like ASL Citizen.
5. **Face landmarks are not needed for these 40 signs** (E09: 0.859 ± 0.009 vs 0.855 ± 0.008 with face;
   WLASL 0.826 vs 0.783). Dropping them removes the slowest MediaPipe model from the browser.
6. **Model size:** 0.41 M parameters loses 1.4 points; 4.2 M gains nothing and is 1.7× slower → 1.6 M is the sweet spot.
7. **Pretraining on 1,043 other ASL signs is the biggest gain: +5 points** (0.910 ± 0.005, macro-F1 0.918,
   WLASL 0.870). The network first learns general hand shapes and movements from 14k clips, so ~20 clips per
   sign are enough to fine-tune. (Pretraining itself: 84.9 % top-1 over 1,043 signs on held-out clips.)
8. **Error analysis (E12):** the most confused pair is GOOD ↔ THANK-YOU (9 of their 23 test clips), which in ASL both
   start as a flat hand at the chin moving forward; next are `_none` ↔ YOU / DEAF / HELP. `_none` recall is 0.89.

**Final model:** E12 (no-face Conv1D+Transformer, pretrained on 1,043 signs, fine-tuned on our 41 labels). It has the best
validation accuracy averaged over 3 seeds (0.922 vs 0.908 for the next best), and on the test signers it reaches
**0.916 top-1, 0.984 top-5, 0.918 macro-F1** (exported seed; 0.910 ± 0.005 over seeds). Trade-offs we accepted:
an extra 16-minute pretraining step, and no facial expressions (fine for these isolated signs, but facial grammar
would matter for full sentences). The exported model is 6.5 MB and needs 3.3 ms per sign on a laptop CPU.

**Live check in the browser.** The exported model was run inside the built extension (MediaPipe in Chrome,
JavaScript segmenter, ONNX Runtime Web) on WLASL test videos played through the setup page:
8 of 10 single-sign videos were recognised correctly (HELLO, YES, HELP, DEAF, GOOD, UNDERSTAND, SORRY, OK;
THANK-YOU was read as GOOD, the same confusion as on the test set, and one WLASL variant of WHAT was rejected as
`_none`), at about 22 processed frames per second including MediaPipe, and a video with three signs separated by
pauses was cut into exactly three segments by the JavaScript segmenter (HELLO, HELP correct). WLASL splits are not
signer-independent, so this is a functional check of the browser pipeline, not a new accuracy number.

**Speech.** Whisper base inside the extension (WebGPU) transcribed a test recording perfectly; the model loads
in ~7 s and a final caption appears ~1–2 s after the speaker stops.

## 6. Deployment

Chrome extension (Manifest V3): popup (start/stop, options), setup page (camera permission, live and
video-file sign test, list of known signs), offscreen engine page (sign pipeline + Whisper worker),
content script (caption overlay for the deaf user) and a page script that wraps `getUserMedia` to draw the
sign captions into the outgoing camera video. Models are loaded from files shipped in the extension; nothing
is trained or downloaded at run time. Unexpected input is handled: low-confidence segments and `_none` are
ignored, too-short or too-long movements are dropped by the segmenter, missing models give a clear message,
WebGPU falls back to WASM, MediaPipe GPU falls back to CPU.

## 7. Challenges and how we solved them

1. **No time to record thousands of clips.** → Public signer-diverse data (ASL Citizen, WLASL), plus
   pretraining on 1,043 other signs.
2. **Different data sources look different** (Holistic vs Tasks landmarks, 4:3 vs 16:9). → Aspect-correct
   coordinates, our own extraction for WLASL, training on both, body-relative normalisation.
3. **"Every movement becomes a word."** → `_none` class built from 800 other signs + a confidence threshold.
4. **Small, noisy validation set** → seed-averaged comparison of the top candidates before choosing.
5. **Python and browser must behave identically.** → One landmark layout file read by both; normalisation
   inside the ONNX graph; the same segmenter in Python and JS; ONNX output checked against PyTorch (< 2e-6).

## 8. Limitations and future work

Isolated signs with pauses only; 40 signs; no fingerspelling; ASL (not Uzbek/Russian Sign Language);
accuracy on public data is higher than what new users will see with their own webcam: our own recordings
and user tests measure this. Future: continuous signing (CTC over sentence data), fingerspelling for names,
more signs and our own signers, text-to-speech of the signed sentence, Uzbek Sign Language data.

## 9. Reuse disclosure

ASL Citizen (Desai et al., 2023; landmarks via Hugging Face `SorensenAI/asl-citizen-poses`, split via
`mage0001/ASLCitizen-3D`), WLASL (Li et al., 2020; `Voxel51/WLASL` mirror), MediaPipe (Google), Whisper base
(OpenAI) via Transformers.js (Hugging Face), ONNX Runtime Web, PyTorch, scikit-learn (baselines only), Chrome
Gemini Nano (optional). The initial project scaffold (extension skeleton, first model code) was drafted with
an AI coding assistant and then debugged, extended, trained and evaluated by the team. Everything else is ours.

## 10. Team contributions

| Member | Work |
|---|---|
| [NAME 1] | [data: …] |
| [NAME 2] | [model: …] |
| [NAME 3] | [extension: …] |
