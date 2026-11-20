# SignBridge: team guide (what is done, what you still do, how to run everything)

Read this top to bottom once. Other docs:
[`REPORT.md`](REPORT.md) (project report draft for eClass) ·
[`PRESENTATION.md`](PRESENTATION.md) (8-slide script that follows the course structure) ·
[`TRAINING_EXPLAINED.md`](TRAINING_EXPLAINED.md) (training in plain language, for Q&A) ·
[`DATA_GUIDE.md`](DATA_GUIDE.md) (how to record your own clips).

## 0. Status

| Part | Status |
|---|---|
| Public ASL data downloaded, cleaned, converted (ASL Citizen + WLASL) | **done**, reproducible with 3 commands |
| Pretraining set (1,043 other ASL signs, 14k clips) | **done**, reproducible |
| 12 experiments (+ seed repeats) compared on the same unseen test signers | **done**, `results/experiments.md` |
| Final sign model trained, exported to ONNX, shipped in the extension | **done**, `extension/public/models/sign/` |
| Whisper speech model shipped in the extension | **done** (download script, 287 MB, too big for git) |
| Extension: popup, setup/test page, captions overlay, captions burnt into outgoing video | **done**, tested in Chrome (setup page + speech + sign model) |
| **Your own recordings** (biggest grade lever: "collected by the team is valued most") | **TO DO**, Section 3 |
| Real 2-laptop test in Google Meet and the Zoom web client | **TO DO**, Section 6 |
| Test with people who never recorded data | **TO DO**, Section 7 |
| Each member commits their own work to GitHub, slides, report, Q&A preparation | **TO DO** |

Every member must be able to explain every part in the Q&A (4 individual questions each).
Suggested roles: **A = data** (recording, cleaning, data figures), **B = model** (experiments,
export, results), **C = extension** (Meet/Zoom tests, demo). Each person also records data.

## 1. One-time setup (every laptop)

Install **Python 3.11**, **Node.js 20+**, **Google Chrome**, **git**. Then in the project folder:

Windows (PowerShell):
```
cd ml
py -3.11 -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
python scripts/download_assets.py --stt        # MediaPipe models + Whisper (~300 MB)
cd ..\extension
npm install
npm run build
```
Mac/Linux: same, with `python3.11 -m venv .venv` and `source .venv/bin/activate`.
(If PowerShell refuses `activate`: `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`.)
With an NVIDIA GPU, install the CUDA build of PyTorch first (pytorch.org), training is ~10× faster.

From now on: `python scripts/...` runs **inside `ml/` with the venv active**, `npm ...` runs **inside `extension/`**.

## 2. Load the extension and try it (5 minutes)

1. `chrome://extensions` → turn on **Developer mode** → **Load unpacked** → choose `extension/dist`. Pin it.
2. Click the SignBridge icon → **Camera setup & sign test page** → **Allow camera**.
3. On that page: **Test live with webcam** (sign one word, drop your hands), or **Test with a video file**.
4. In a Google Meet tab: reload the tab, click the icon, press **Start**. First start takes 10–30 s (models load).

## 3. Record your own data (TO DO: most important)

The guidelines give the most credit for data the team collected. Our pipeline is ready for it.

```
python scripts/record.py --signer ali --labels vocab.txt --reps 20
```
`ali` = your short name. Keys: SPACE record one clip · N/P next/previous sign · D delete last · Q quit.
One clip = hands down → sign **once** → hands down (2.5 s). Learn each sign from the ASL Citizen
reference ("seed") signer first; WLASL / ASL Citizen videos of every sign are in `data/raw/`
after Section 4, or search the sign on handspeak.com / lifeprint.com.
**`_none` matters**: scratch your face, fix your hair, touch glasses, wave, stretch, pick up a cup.
Vary distance, lighting, clothes, sitting/standing every ~5 clips. Friends can add `--reps 5`.

Then:
```
python scripts/extract_videos.py --root ../data/videos --source own
python scripts/build_index.py --labels vocab.txt --test-signers own:ali     # ali = test only, others train
python scripts/train.py --arch convtx --init ../runs/pretrain_convtx/best.pt --out ../runs/convtx_ft_own
```
Compare `runs/convtx_ft_own/report.json` with `runs/convtx_ft/report.json`: the `test_own` number
(accuracy on a teammate the model never saw) is the most convincing number for your presentation,
and "before vs after adding our data" is exactly the comparison the guidelines ask for (Section 03).
Add the row to `ml/scripts/run_experiments.py` (`EXPERIMENTS`) and run `--summary` to update the table.
Recording 3 people × 41 labels × 20 clips ≈ 2 hours per person.

## 4. Reproduce the data (already done on the dev laptop; ~1–2 h, mostly download)

```
python scripts/download_aslcitizen.py                 # 41 labels: 2,137 clips (landmarks of ASL Citizen)
python scripts/download_wlasl.py                      # 325 raw videos of our signs
python scripts/extract_videos.py --csv ../data/raw/wlasl/wlasl_subset.csv --source wlasl   # OUR MediaPipe extraction
python scripts/build_index.py --labels vocab.txt      # cleaning + data/index.csv + data/clean_report.json
python scripts/visualize_data.py                      # figures for slides (results/)
python scripts/download_aslcitizen.py --pretrain 1000 # pretraining set, 14,310 clips (~1 h)
python scripts/build_index.py --root ../data/pretrain --out ../data/pretrain_index.csv --min-per-class 5
```

## 5. Experiments, final model, export

```
python scripts/run_experiments.py      # every row of the comparison table (skips finished ones)
python scripts/export_onnx.py --ckpt ../runs/<selected>/best.pt
cd ../extension && npm run build       # then reload the extension in chrome://extensions
```
`results/experiments.md` is the comparison table; `results/*.png` are the figures.
`python scripts/live_demo.py` tests the exported model on your webcam without Chrome.

## 6. Meeting test (TO DO)

Two laptops in the same Google Meet. Laptop 1 = deaf user (extension). Laptop 2 = hearing user (nothing installed).
1. Laptop 1: reload the Meet tab, popup → tick all boxes → **Start**.
2. Laptop 2 speaks → subtitles appear on Laptop 1 (bottom of the screen).
3. Laptop 1 signs (one sign, hands down; pause 2 s at the end of a sentence) → Laptop 2 sees the
   text **inside Laptop 1's camera video**. If not: turn the camera off and on in Meet on Laptop 1
   (the camera must be (re)opened after the extension loaded).
4. Zoom: join **from the browser** (app.zoom.us/wc), not the desktop app. Repeat 2–3.
5. Write down both delays (stopwatch) for the presentation.

Speed check: while running, the popup status shows `signs N fps, M ms/frame, lag L ms`. Healthy is
≥ 20 fps and lag < 100 ms (on the dev laptop: 24 fps with Whisper running at the same time). A green
"✋ signing…" badge at the top of the Meet page means the camera sees your hands; "not sure (X?), please
sign again" means a sign was cut out but rejected.
Logs: `chrome://extensions` → SignBridge → "service worker" / "offscreen.html" links.
After code changes: `npm run build` → reload icon on the extension card → reload the Meet tab.

Tuning without retraining: `shared/landmark_layout.json` → `segmenter`
(`end_gap_ms` 350 → 500 if one sign is split in two; `max_ms` → 4500 if long signs are cut);
`export_onnx.py --threshold 0.65` if too many wrong words, `0.45` if signs are ignored.

## 7. User test (TO DO)

2+ people who never recorded data sign 20 words each from `vocab.txt` on the setup page. Fill in:

| Tester | Sign shown | Recognised as | Correct? |
|---|---|---|---|

This is your "real-world accuracy" slide and great material for "Challenges" and "Limitations".

## 8. GitHub

Everyone commits their own part (recordings scripts/notes, experiment rows, extension fixes, docs)
from their own account. The guidelines look at "a GitHub history that shows steady work from every
team member". Data, runs and the Whisper model are in `.gitignore` (too big); the trained sign model
`extension/public/models/sign/` **is** committed so the demo runs right after cloning.

## 9. Before presentation day

- Run the demo on the **presenting laptop** (Section 2 + 6). Record a 1-minute backup screen recording.
- Fill in names and IDs in `PRESENTATION.md` / `REPORT.md`; every member rehearses their own slides.
- Know the answers to: why landmarks instead of pixels? why signer-independent test? why this model
  (see `results/experiments.md`)? what is reused vs built (README "Built vs reused")?
