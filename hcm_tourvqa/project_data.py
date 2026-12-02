import json
import re
import unicodedata
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

__all__ = [
    "JsonDict", "Vector", "ImageIndex", "ModelPack", "RagPack",
    "ROOT", "DATA_ROOT", "META_ROOT", "LANDMARKS_PATH", "QA_PATH", "INDEX_PATH", "INDEX_META_PATH",
    "INDEX_INFO_PATH", "BACKGROUND_ID", "UNKNOWN_LOG_PATH", "CALIBRATION_PATH",
    "LANDMARKS", "QA_DATA", "LANDMARK_BY_ID", "LANDMARK_BY_NAME", "LANDMARK_INDEX", "normalize_text",
]


JsonDict = dict[str, Any]
Vector = npt.NDArray[Any]
ImageIndex = tuple[npt.NDArray[np.float32], list[JsonDict], npt.NDArray[np.int64]]
ModelPack = tuple[Any, Any, str, Any]
RagPack = tuple[Any, list[JsonDict], npt.NDArray[np.float32]]

ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = ROOT / "vqa_dataset" / "data"
META_ROOT = DATA_ROOT / "metadata"
LANDMARKS_PATH = META_ROOT / "landmarks.json"
QA_PATH = META_ROOT / "vqa_dataset.json"
INDEX_PATH = ROOT / "artifacts" / "image_index.npz"
INDEX_META_PATH = ROOT / "artifacts" / "image_index_meta.json"
INDEX_INFO_PATH = ROOT / "artifacts" / "image_index_info.json"
BACKGROUND_ID = "__background__"
UNKNOWN_LOG_PATH = ROOT / "artifacts" / "unknown_candidates.jsonl"
CALIBRATION_PATH = ROOT / "artifacts" / "threshold_calibration.json"


with open(LANDMARKS_PATH, "r", encoding="utf-8") as f:
    LANDMARKS: list[JsonDict] = json.load(f)

with open(QA_PATH, "r", encoding="utf-8") as f:
    QA_DATA: list[JsonDict] = json.load(f)

LANDMARK_BY_ID: dict[str, JsonDict] = {x["id"]: x for x in LANDMARKS}
LANDMARK_BY_NAME: dict[str, JsonDict] = {x["landmark"]: x for x in LANDMARKS}
LANDMARK_INDEX: dict[str, int] = {x["id"]: i for i, x in enumerate(LANDMARKS)}


def normalize_text(s: str) -> str:
    s = (s or "").lower().strip().replace("đ", "d")
    s = unicodedata.normalize("NFD", s)
    s = "".join(c for c in s if unicodedata.category(c) != "Mn")
    s = re.sub(r"[^a-z0-9\s]", " ", s)
    return re.sub(r"\s+", " ", s).strip()
