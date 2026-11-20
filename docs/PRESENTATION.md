# Presentation (8 slides + live demo, follows the course structure in Section 06)

Speakers: **A = data**, **B = model**, **C = extension**. Every member must also be ready to answer
questions about the other parts (4 individual questions each). Numbers come from `results/experiments.md`.
Figures to put on slides are in `results/`.

---

### Slide 1: Title (A, 20 s)
**SignBridge: real-time sign language ⇄ text captions for video calls**
[NAME 1, ID] · [NAME 2, ID] · [NAME 3, ID]
*"A Chrome extension that lets a deaf signer and a hearing person talk in Google Meet and Zoom: signs become text, speech becomes subtitles, all on the laptop."*

### Slide 2: Problem definition (A, 45 s)
- Video calls are built for speaking and listening. Meet/Zoom caption speech, but **nothing turns sign language into text**.
- A deaf signer needs a human interpreter (expensive, rarely available) or must type in the chat (slow).
- AI connection: sign recognition = classifying movement sequences (our model); speech recognition (Whisper); language model for sentences.

### Slide 3: Proposed solution (C, 60 s)
- **Deaf user signs** → webcam → our model → text **drawn into their own camera video**: the hearing person needs nothing installed.
- **Hearing user speaks** → meeting-tab audio → Whisper → **subtitles** for the deaf user.
- Useful because: free, private (nothing leaves the laptop), works in the meeting apps people already use.
- Why webcam, not screen recording: full-quality video of exactly the signer; screen capture is a small compressed tile mixed with others and records private content.

### Slide 4: Methodology (B, 90 s)
Diagram: `webcam → MediaPipe (79 points/frame) → segmenter (one sign) → OUR Conv1D+Transformer → word → sentence → video caption`.

| Built by us | Reused (credited) |
|---|---|
| vocabulary + gloss mapping, `_none` class, cleaning, aspect-correct coordinates, WLASL landmark extraction | ASL Citizen landmarks, WLASL videos |
| normalisation, augmentation, segmenter (Python + JS) | MediaPipe landmark models |
| **all models** (Conv1D+Transformer with hand-written attention, BiGRU, MLP), training, pretraining + fine-tuning, evaluation, ONNX export | PyTorch layers, scikit-learn (baselines) |
| the whole extension, rule-based sentence builder | Whisper base, Transformers.js, ONNX Runtime Web, Gemini Nano |

Key techniques: landmarks instead of pixels (background/lighting/skin colour independent, model of a few MB);
body-centred, shoulder-scaled features with velocities and hand shape, **inside** the ONNX model; data
augmentation; transfer learning (pretraining on 1,043 other signs).

### Slide 5: Challenges & solutions (A + B, 60 s)
1. **Not enough data for 41 classes** (≈20 training clips per sign) → two public datasets with many Deaf signers + pretraining on 1,043 other signs [+ our own recordings].
2. **Data from different sources looks different** (MediaPipe Holistic vs Tasks, 4:3 vs 16:9 video) → aspect-correct coordinates (a real bug we found), our own extraction for WLASL, body-relative normalisation.
3. **"Every movement becomes a word"** → `_none` class from 800 other signs + confidence threshold.
4. **Python and Chrome must agree** → one shared layout file, normalisation inside ONNX, ONNX checked against PyTorch.
*Learned:* honest evaluation needs unseen people; data quality beats model size.

### Slide 6: Experiments & results (B, 90 s)
- Data: 2,458 clips of 41 labels (ASL Citizen: 52 Deaf/HH signers; WLASL: 325 videos we ran through our own MediaPipe extraction) + 14,301 clips of 1,043 other signs for pretraining [+ our recordings]. Cleaning removed 4 clips. Figure: `results/data_per_label.png`.
- Metrics: top-1 accuracy and macro-F1 on **ASL Citizen test signers never seen in training**.
- Comparison table (key rows from `results/experiments.md`):

| # | Approach | Test top-1 | Macro-F1 |
|---|---|---|---|
| E01 | Most frequent class | 0.387 | 0.014 |
| E03 | Random forest (classical) | 0.598 | 0.511 |
| E05 | Our BiGRU | 0.826 | 0.829 |
| E06 → E08 | Our Conv1D+Transformer, without → with augmentation | 0.820 → 0.855 ± 0.008 | 0.821 → 0.864 |
| E09 | + no face landmarks (faster) | 0.859 ± 0.009 | 0.880 |
| **E12** | **+ pretraining on 1,043 other signs** ✔ | **0.910 ± 0.005** | **0.918** |

- Why this model: E12 has the best validation accuracy averaged over 3 seeds; pretraining gave +5 points, augmentation +4, adding WLASL +7 points on our own extraction pipeline; dropping the face costs nothing and removes the slowest landmark model. Trade-off: extra 16-min pretraining, no facial grammar. Main error: GOOD ↔ THANK-YOU (same start at the chin).
- Figures: `results/experiments.png`, `results/confusion_matrix.png`, `results/per_class.png`.

### Slide 7: Live demo (C, ~2 min): switch to the browser
1. Setup page: **Test live with webcam**: sign HELLO, THANK-YOU, DEAF (hands down between signs) → words appear, then the sentence.
2. Google Meet with a second laptop: press **Start**; sign *ME DEAF* → the hearing laptop sees "I am deaf." in our video.
3. The hearing teammate speaks → subtitles appear on the deaf user's screen.
4. Say how it's connected: the extension loads our `model.onnx` from its files; MediaPipe gives landmarks, our model gives the sign, a page script draws the caption into the camera stream.
*(Backup: the video-file test on the setup page + a screen recording.)*

### Slide 8: Conclusion (A, 30 s)
- Achieved: a working two-way caption system; our own sign model at 91% top-1 on unseen signers, running in real time in Chrome; speech captions in ~1–2 s.
- Matters: lets deaf signers join everyday calls without an interpreter or typing.
- Limits / next: 40 isolated signs with pauses, no fingerspelling, ASL only → continuous signing, more signs, Uzbek Sign Language.
- **Takeaway:** *"With landmarks, a small model we built ourselves can make video calls work both ways for deaf signers, for free and offline."*

---
**Q&A preparation (everyone):** why signer-independent testing? why landmarks? what does attention do here?
what is macro-F1 and why use it? why did no-face / pretraining help or not? what happens with a sign that is
not in the vocabulary? how does the caption get into the other person's video? what did *you* build?
