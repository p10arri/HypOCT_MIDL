import os
import runpy
from functools import lru_cache
from pathlib import Path

PROJ_ROOT = Path(__file__).resolve().parents[2]          # .../HypOCT_MIDL
PRIVATE_DIR = PROJ_ROOT / ".private"
DATA_DIR = PROJ_ROOT / "data"
PROCESSED_DATA_DIR = DATA_DIR / "processed"

_PATH_FILE_CANDIDATES = ("dataset_path", "dataset_path.py")

DATASET_PATH_KEYS = {
    "kermany": "KERMANY_DATASET_PATH",
    "nineclasses": "NINECLASSES_DATASET_PATH",
    "octdl": "OCTDL_DATASET_PATH",
}


@lru_cache(maxsize=1)
def _private_config() -> dict:
    for name in _PATH_FILE_CANDIDATES:
        f = PRIVATE_DIR / name
        if f.is_file():
            ns = runpy.run_path(str(f))
            return {k: v for k, v in ns.items() if k.isupper()}
    return {}


def _resolve(raw: str) -> Path:
    p = Path(os.path.expanduser(raw))
    if p.is_absolute():
        return p
    for base in (PROJ_ROOT, PROJ_ROOT.parent, Path.cwd()):
        if (base / p).exists():
            return (base / p).resolve()
    return (PROJ_ROOT.parent / p).resolve()


def get_dataset_path(dataset: str) -> Path:
    """Return the raw-data location of `dataset` ("kermany", "nineclasses", "octdl")."""
    key = DATASET_PATH_KEYS.get(dataset.lower())
    if key is None:
        raise KeyError(f"Unknown dataset '{dataset}'. Known: {sorted(DATASET_PATH_KEYS)}")

    raw = os.environ.get(key) or _private_config().get(key)
    if raw is None:
        raise FileNotFoundError(
            f"No path configured for '{dataset}'. Define {key} in "
            f"{PRIVATE_DIR / 'dataset_path'} or export it as an environment variable."
        )
    return _resolve(str(raw))