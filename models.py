from pathlib import Path
import urllib.request
import urllib.error

ROOT = Path(__file__).resolve().parent

## Download the model locally, offline mode comptabile
def get_model(url: str, filename: str) -> Path:
    MODEL_PATH = ROOT / "models" / filename

    if not MODEL_PATH.exists():
        MODEL_PATH.parent.mkdir(exist_ok=True)
        print("Downloading Mediapipe model(s)...")

        try:
            data = urllib.request.urlopen(url, timeout=30).read()
        except urllib.error.URLError as e:
            raise RuntimeError(f"Unable to download {url} to {ROOT}") from e

        MODEL_PATH.write_bytes(data)
    
    return MODEL_PATH

