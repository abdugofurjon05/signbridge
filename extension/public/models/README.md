# Models shipped inside the extension

These folders are filled by scripts, not by hand:

| Folder | Filled by |
|---|---|
| `sign/model.onnx`, `sign/sign_config.json` | `python ml/scripts/export_onnx.py` (your trained sign model) |
| `onnx-community/whisper-base/` | `python ml/scripts/download_assets.py --stt` |
| `../mediapipe/models/*.task` | `python ml/scripts/download_assets.py` |

`npm run build` copies everything in `public/` into `dist/`.
