"""3D background for the CropAI dashboard."""
import base64
import io
import json
from pathlib import Path

from PIL import Image

TEMPLATE = Path(__file__).resolve().parent / "cropai_3d.html"


def _thumbnail(rgb_array):
    """Return a small JPEG data URL for one sampled frame."""
    image = Image.fromarray(rgb_array)
    image.thumbnail((360, 360))
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=80)
    return "data:image/jpeg;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")


def build_3d_background(previews=(), maturity_pct=None):
    """Fill the 3D scene with the latest video frames and maturity progress, if any."""
    data = {
        "frames": [_thumbnail(item["image"]) for item in previews],
        "maturity": maturity_pct,
    }
    return TEMPLATE.read_text(encoding="utf-8").replace("__CROPAI_DATA__", json.dumps(data))
