# SignBridge

**Real-time American Sign Language ⇄ text captions for Google Meet and Zoom (web), as a Chrome extension that runs fully on your laptop.**

*Artificial Intelligence [202602-SOC4040], Inha University in Tashkent, Fall 2026: team project.*

- **The deaf user signs** → the extension recognises the signs from their webcam with **our own trained model** → the text is **drawn into their camera video**, so the hearing person reads it in the meeting without installing anything.
- **The hearing user speaks** → the extension transcribes the meeting audio with Whisper (free, open source, shipped inside the extension) → the **deaf user sees live subtitles**.

No server, no API key, no cost per minute; video and audio never leave the computer.

```
                      DEAF USER'S CHROME (extension installed)                         HEARING USER
 ┌────────────────────────────────────────────────────────────────────────────┐
 │ webcam ─► MediaPipe landmarks ─► segmenter ─► OUR SIGN MODEL ─► words        │
 │           (79 points / frame)    (one sign)    (ONNX, ~6 MB)       │          │
 │                                                  sentence builder ◄┘          │
 │                                           (Gemini Nano, or our rules)         │
 │ Meet/Zoom camera track ◄── text drawn into the video ◄──┘                     │── video ──► reads the
 │                                                                               │             signed text
 │ meeting-tab audio ─► Whisper base (WebGPU / WASM) ─► subtitles for deaf user │◄── voice ── speaks
 └────────────────────────────────────────────────────────────────────────────┘
```

## Results

Sign model, **41 classes** (40 signs + `_none`), tested on ASL Citizen **test signers that never appear in training**:

| # | Approach (all neural models written and trained by us) | Test top-1 | Macro-F1 | Notes |
|---|---|---|---|---|
| E01 | Most frequent class | 0.387 | 0.014 | the floor (`_none` is the biggest class) |
| E03 | Random forest on clip statistics | 0.598 | 0.511 | classical baseline |
| E04 | MLP, pooled frame features | 0.835 | 0.837 | no time order |
| E05 | Bidirectional GRU | 0.826 | 0.829 | 30 ms on CPU |
| E08 | Conv1D + Transformer | 0.855 ± 0.008 | 0.864 | 3 seeds |
| E09 | E08 without face landmarks | 0.859 ± 0.009 | 0.880 | 3 seeds, faster in the browser |
| **E12** | **E09 pretrained on 1,043 other ASL signs, fine-tuned** | **0.910 ± 0.005** | **0.918** | **selected** (3 seeds) |

Full table with all 12 experiments (augmentation, data versions, model sizes): [`results/experiments.md`](results/experiments.md).
Final model: 1.6 M parameters, 6.5 MB ONNX, 3.3 ms per sign on CPU, top-5 0.984. Most confused pair: GOOD ↔ THANK-YOU
(both start as a flat hand at the chin). Inside the built extension it runs at ~22 fps including MediaPipe.

Speech: Whisper base in the extension transcribed our test recording word for word (WebGPU), loads in 4–7 s,
final captions ~1–2 s after the speaker stops.

![experiments](results/experiments.png)

**Similar signs.** When the model hesitates between signs (e.g. GOOD 0.42, THANK-YOU 0.38) it keeps its top
guesses instead of only the first one. The sentence picks the guess that forms a known phrase
(`ME` + `GOOD/THANK-YOU?` → "I am good."); what context cannot decide (YESTERDAY / TOMORROW) is shown to the
deaf user as "not sure: YESTERDAY or TOMORROW", so they can sign it again. This uses the model's top-5 accuracy
(0.984) instead of only its top-1, and signs that were rejected before (no single guess ≥ 0.55) are now kept as
"one of these" when the model is sure it is not `_none`.

**Sentence builder: our rules vs Gemini Nano**, on 32 signed sentences (20 of them not covered by our phrase
templates), see [`results/sentence_builders.md`](results/sentence_builders.md):

| Builder | Exact match (20 open / all 32) | Meaning kept | Grammatical | Time |
|---|---|---|---|---|
| **Our rules** (default) | 12/20 · 24/32 | **32/32** | 24/32 | < 1 ms |
| Gemini Nano (opt-in) | 8/20 · 17/32 | 29/32 | **32/32** | 355 ms |

Gemini Nano writes better English but changed the meaning of 3 sentences (WHO YOU → "You are asking who.").
For captions, clumsy but true beats fluent but wrong, so our rules stay the default.


## Run the demo (no training needed)

Requirements: Python 3.11, Node.js 20+, Google Chrome. The trained sign model is already in the repository.

```bash
cd ml
python -m venv .venv && source .venv/bin/activate        # Windows: py -3.11 -m venv .venv; .venv\Scripts\activate
pip install -r requirements.txt
python scripts/download_assets.py --stt                  # MediaPipe models + Whisper speech model (~300 MB)
cd ../extension
npm install
npm run build
```
1. Chrome → `chrome://extensions` → **Developer mode** → **Load unpacked** → select `extension/dist`.
2. Click the SignBridge icon → **Camera setup & sign test page** → **Allow camera**.
   Try **Test live with webcam** (sign one word, then drop your hands) or **Test with a video file**.
   The log shows the model's top guesses for every sign; **Run comparison** (bottom) compares the two sentence builders.
3. Open a Google Meet call (or Zoom → "join from your browser"), reload the tab, click the icon → **Start**.

The setup page lists the 40 signs the model knows. Sign one word at a time and lower your hands between signs; pause 2 s to finish a sentence.
Popup option **Smarter sentences with Gemini Nano** is off by default (see the comparison above).
**Introducing yourself:** names are fingerspelled in ASL, which our model cannot read. Type your name once in the popup
(**My name**); signing ME NAME then gives "My name is …" (HELLO ME NAME gives "Hello, my name is …"). The name comes from the setting, not from recognition.
Extension unit tests: `cd extension && npm test`.

## Reproduce everything (data → experiments → model → extension)

```bash
cd ml                                                     # venv active
python scripts/download_aslcitizen.py                     # ASL Citizen landmarks of our 41 labels
python scripts/download_wlasl.py                          # WLASL raw videos of our signs
python scripts/extract_videos.py --csv ../data/raw/wlasl/wlasl_subset.csv --source wlasl   # our MediaPipe extraction
python scripts/build_index.py --labels vocab.txt          # cleaning + splits -> data/index.csv
python scripts/download_aslcitizen.py --pretrain 1000     # pretraining set (1,043 other signs)
python scripts/build_index.py --root ../data/pretrain --out ../data/pretrain_index.csv --min-per-class 5
python scripts/run_experiments.py                         # all experiments + results/experiments.md + figures
python scripts/visualize_data.py                          # data / preprocessing figures
python scripts/export_onnx.py --ckpt ../runs/convtx_ft/best.pt   # selected model -> extension
python scripts/live_demo.py                               # optional: webcam test without Chrome
cd ../extension && npm run build
```
Own recordings: `python scripts/record.py --signer <name> --labels vocab.txt`, then
`extract_videos.py --root ../data/videos --source own` (see [`docs/GUIDE.md`](docs/GUIDE.md)).

## Key design decisions

| Decision | Why |
|---|---|
| **Webcam, not screen recording** | Full-quality, 20–30 fps video of exactly the signer. A screen capture would give a small, compressed, sometimes frozen tile mixed with other participants, and would capture private screen content. |
| **Meeting-tab audio for speech** (`chrome.tabCapture`) | Contains only the *other* participants' voices, not the deaf user's microphone. |
| **Landmarks, not pixels** | 79 MediaPipe points per frame: independent of background, lighting and skin colour; a few MB model that runs in real time in the browser. |
| **Captions drawn into the outgoing camera video** | Only the deaf user installs anything; works in any meeting app that uses `getUserMedia`. |
| **Whisper base** for speech | Best free model that runs fully in the browser (WebGPU, WASM fallback), multilingual (English, Russian, Uzbek…), MIT licence, ships inside the extension. `whisper-small` is more accurate but ~2× slower, `whisper-tiny` faster but weaker. |
| **Signer-independent evaluation** | Test signers never appear in training, so the accuracy is what a new user can expect. |
| **Top guesses, not only the best one** | Similar signs (GOOD / THANK-YOU) are the main error; the right sign is in the top 5 for 98.4% of test clips. Sentence context decides, and anything undecided is shown to the deaf user instead of silently guessed. |
| **Rule-based sentences by default, Gemini Nano opt-in** | Measured: Nano is more fluent but changed the meaning in 3 of 32 sentences, and only runs on strong PCs. Rules are predictable and identical on every computer. The deaf user sees the signed words under each sentence (`signed: ME GOOD`). |

## Built by us vs reused

| Part | Built by the team | Reused (credited) |
|---|---|---|
| Data | Vocabulary choice and gloss mapping; `_none` class design (800 other signs, synonyms removed); WLASL landmark extraction with our pipeline; cleaning rules; aspect-ratio-correct coordinates; recording tool for our own clips | ASL Citizen landmarks (Microsoft Research; Hugging Face copy `SorensenAI/asl-citizen-poses`), official split CSV (via `mage0001/ASLCitizen-3D`), WLASL videos (`Voxel51/WLASL` mirror + official annotations) |
| Preprocessing | Trimming, resampling, normalisation (body-centred, shoulder-scaled, velocities, hand shape), augmentation, the live segmenter, identical Python and JavaScript versions | MediaPipe hand / pose / face landmarkers (Google, Apache-2.0) |
| Sign model | All architectures (Conv1D + hand-written attention transformer, BiGRU, MLP), training loop, pretraining + fine-tuning, evaluation, ONNX export with normalisation inside the graph | PyTorch building blocks (Linear, Conv1d, LayerNorm, GRU), scikit-learn for the classical baselines |
| Speech | Audio capture, resampling, voice-activity segmentation, partial/final caption logic, hallucination filter | Whisper base (OpenAI, MIT) via Transformers.js (Hugging Face) |
| Sentences | Rule-based gloss → English builder (word order, templates); choosing between the model's top guesses by phrase context; 32-sentence test set and rules vs Nano comparison | Chrome built-in Gemini Nano (Prompt API), optional |
| Extension | Everything: popup, setup/test page, offscreen engine, captions overlay, video caption burn-in, build | ONNX Runtime Web, esbuild |

## Repository layout

```
shared/landmark_layout.json   single source of truth for landmarks + segmenter (Python AND JavaScript)
ml/                           everything to build the sign model (Python)
  vocab.txt                   our 40 signs + _none
  aslcitizen_map.csv          ASL Citizen gloss -> our label
  signbridge_ml/              layout, MediaPipe extractor, sequence utils, dataset + augmentation, models
  scripts/                    download_*, extract_videos, build_index, train, baselines, run_experiments,
                              visualize_data, export_onnx, live_demo, record
results/                      experiment table + figures, sentence builder comparison (committed)
extension/                    Chrome extension (Manifest V3, plain JS + esbuild)
  src/background/             service worker: start/stop, relays captions
  src/offscreen/              engine: Whisper worker + sign recognition
  src/inject/                 runs in the Meet/Zoom page: draws captions into the outgoing camera video
  src/content/                caption overlay for the deaf user
  src/popup/, src/setup/      UI, camera permission, live / video-file sign test page, sentence builder comparison
  src/shared/                 landmarks + segmenter (twins of the Python code), sign recognizer,
                              candidates.js (top guesses), sentence builder, sentence-eval.js (test set)
  test/                       unit tests (npm test)
  public/models/sign/         OUR trained model (model.onnx + sign_config.json)
docs/                         GUIDE (team guide), REPORT, PRESENTATION, TRAINING_EXPLAINED, DATA_GUIDE
```

## Limitations

- 40 signs, one at a time with hands lowered between signs (no continuous signing, no fingerspelling).
- Chrome desktop only; Zoom only in the web client.
- Trained mostly on public data from signers in the US; accuracy on new signers in real webcam conditions must be measured with our own user tests.
- Gemini Nano (optional) needs a strong PC and can change the meaning of a sentence; the rule-based builder is the default.
- The rule-based builder still writes broken English for some open sentences ("Who you?", "You understand I.").
- Not yet tested end to end in a real two-laptop Meet / Zoom call.
- Meet/Zoom change their pages often; if captions stop appearing in the video, check `extension/src/inject/inject.js`.

## Licences of reused data

ASL Citizen: Microsoft Research licence (non-commercial research). WLASL: C-UDA (academic use only). Both are fine for a university project; check them before publishing the extension publicly. Whisper: MIT. MediaPipe: Apache-2.0.
