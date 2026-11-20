"""Download everything the project needs that is not code.

  python scripts/download_assets.py                 # MediaPipe models (needed for data + extension)
  python scripts/download_assets.py --stt           # + Whisper speech model for the extension
  python scripts/download_assets.py --stt --stt-model onnx-community/whisper-small

MediaPipe .task files go to ml/assets/mediapipe/ AND extension/public/mediapipe/models/
(the extension must use exactly the same models as training).
Whisper goes to extension/public/models/<repo id>/ so it ships inside the extension.
"""
import argparse
import shutil
import urllib.request

from _path import EXT_PUBLIC, ML_DIR

MP = "https://storage.googleapis.com/mediapipe-models"
MEDIAPIPE_MODELS = {
    "hand_landmarker.task": f"{MP}/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task",
    "pose_landmarker_lite.task": f"{MP}/pose_landmarker/pose_landmarker_lite/float16/latest/pose_landmarker_lite.task",
    "face_landmarker.task": f"{MP}/face_landmarker/face_landmarker/float16/latest/face_landmarker.task",
}

# Only the ONNX variants the extension actually loads (keeps the extension small):
#   WebGPU: encoder fp32 + decoder q4      WASM fallback: encoder q8 + decoder q8
STT_PATTERNS = [
    "*.json",
    "onnx/encoder_model.onnx",
    "onnx/encoder_model_quantized.onnx",
    "onnx/decoder_model_merged_q4.onnx",
    "onnx/decoder_model_merged_quantized.onnx",
]


def download_mediapipe():
    dst_ml = ML_DIR / "assets" / "mediapipe"
    dst_ext = EXT_PUBLIC / "mediapipe" / "models"
    dst_ml.mkdir(parents=True, exist_ok=True)
    dst_ext.mkdir(parents=True, exist_ok=True)
    for name, url in MEDIAPIPE_MODELS.items():
        target = dst_ml / name
        if not target.exists():
            print(f"downloading {name}")
            urllib.request.urlretrieve(url, target)
        shutil.copy2(target, dst_ext / name)
    print(f"MediaPipe models -> {dst_ml} and {dst_ext}")


def download_stt(repo_id: str):
    from huggingface_hub import snapshot_download

    dst = EXT_PUBLIC / "models" / repo_id
    snapshot_download(repo_id=repo_id, local_dir=dst, allow_patterns=STT_PATTERNS)
    size = sum(p.stat().st_size for p in dst.rglob("*") if p.is_file()) / 1e6
    print(f"{repo_id} -> {dst} ({size:.0f} MB)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stt", action="store_true", help="also download the Whisper model")
    ap.add_argument("--stt-model", default="onnx-community/whisper-base")
    a = ap.parse_args()
    download_mediapipe()
    if a.stt:
        download_stt(a.stt_model)
