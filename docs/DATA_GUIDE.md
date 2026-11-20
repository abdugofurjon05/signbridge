# Data guide

Your model will only ever be as good as the data. Read this before recording.

## 1. Choosing signs

- Our vocabulary is `ml/vocab.txt` (40 signs + `_none`). Do not rename labels after recording starts.
- Always include `_none`: scratching your face, fixing hair, waving at the camera, touching glasses, resting. This teaches the model to say "not a sign" instead of guessing.
- Avoid signs that differ only in tiny finger detail at first. Add them later once the basics work.
- Use the exact sign forms used by your target Deaf community. Ask a Deaf signer or teacher to check them if you can.

## 2. Recording protocol (`scripts/record.py`)

Each clip has three parts:

1. **Hands down** (out of frame or in your lap) at the start.
2. Sign **once**, at normal speed.
3. **Hands down** again before the clip ends (2.5 s by default; use `--seconds 3` for long signs).

This matches the live segmenter exactly: it starts when the hands appear and stops when they drop.

**Vary things between takes** so the model doesn't memorise one setting:
- distance from the camera (arm's length to ~1.5 m)
- position in the frame (centre, a bit left / right)
- speed (slightly slower or faster)
- lighting (window, ceiling light, evening)
- clothing (short / long sleeves), glasses on / off
- sitting / standing, with different backgrounds

**Framing:** head to waist visible, both elbows in frame, the camera roughly at face height.

**Quantity:** about 25 clips per sign per person. Extra people are worth more than extra clips: 10 clips from a 4th person helps more than 25 more clips from you.

## 3. Checking data

- After `extract_videos.py`, every line shows "hands in X%". Delete or re-record clips where hands are detected in < 30% of frames.
- `build_index.py` prints counts per label. Keep them roughly balanced.
- Watch 5 random clips per sign. Wrong labels are the most damaging error.

## 4. Public datasets we use

| Dataset | What we take | How | Licence |
|---|---|---|---|
| ASL Citizen (Microsoft Research, 52 Deaf/HH signers) | landmarks of our 40 signs (2,137 clips incl. 800 `_none`) + 14,310 clips of 1,043 other signs for pretraining | `download_aslcitizen.py` (Hugging Face copy of the MediaPipe Holistic landmarks + official split) | MSR non-commercial research licence |
| WLASL (Li et al. 2020) | 325 raw videos of our signs | `download_wlasl.py` → `extract_videos.py` (our extraction) | C-UDA, academic use only |
| Kaggle GISLR `asl-signs` (optional) | landmarks of 18 of our signs | needs a Kaggle account: `convert_gislr.py` | competition rules |

All three are fine for a university project. Check the licences before publishing the extension on the Chrome Web Store.

## 5. Splits

- ASL Citizen's official split already separates people: train / val / test signers never overlap.
- For your own recordings: `build_index.py --test-signers own:<name>` keeps one teammate out of training (split `test_own`).

## 6. Privacy

You are recording people's faces. Get written consent, store videos on team machines only, and don't upload them publicly. The extension itself never sends video or audio anywhere.
