import json
import os
from typing import Any, Dict

_CONFIG_DIR = os.path.dirname(os.path.abspath(__file__))
_CONFIG_PATH = os.path.join(_CONFIG_DIR, "config.json")

def _load_config() -> Dict[str, Any]:
    with open(_CONFIG_PATH) as fh:
        return json.load(fh)

_CONFIG: Dict[str, Any] = _load_config()

TARGET_WIDTH: int = _CONFIG["input_resolution"]["width"]
TARGET_HEIGHT: int = _CONFIG["input_resolution"]["height"]
OUTPUT_SCALE: int = _CONFIG["output_scale"]
INFERENCE_CONFIG: Dict[str, Any] = _CONFIG.get("inference_config", {})
