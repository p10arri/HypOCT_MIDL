"""
Build processed datasets into data/processed/<name>/.

    python -m src.data.build_datasets --dataset octdl
    python -m src.data.build_datasets --dataset kermany --test          # 5 images per split -> kermany_TEST/
    python -m src.data.build_datasets --dataset all
    python -m src.data.build_datasets --dataset nineclasses3d --overwrite

Raw-data paths come from .private/dataset_path (see src/data/paths.py).
"""
import argparse

from loguru import logger

from src.data.builders import BUILDERS
from src.data.paths import PROCESSED_DATA_DIR, get_dataset_path


def build(name: str, test: bool = False, test_samples: int = 5, overwrite: bool = False) -> None:
    builder_cls, path_key = BUILDERS[name]
    source = get_dataset_path(path_key)
    output_dir = PROCESSED_DATA_DIR / f"{builder_cls.name}_TEST" if test else None

    logger.info(f"Building '{name}' from {source}" + (" (TEST subset)" if test else ""))
    builder = builder_cls(source, output_dir=output_dir)
    builder.build(limit_per_split=test_samples if test else None, overwrite=overwrite)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", required=True, choices=[*BUILDERS, "all"])
    parser.add_argument("--test", action="store_true", help="build a small <name>_TEST subset")
    parser.add_argument("--test-samples", type=int, default=5, help="raw rows per split in --test mode")
    parser.add_argument("--overwrite", action="store_true", help="delete and rebuild if it already exists")
    args = parser.parse_args()

    names = list(BUILDERS) if args.dataset == "all" else [args.dataset]
    for name in names:
        build(name, args.test, args.test_samples, args.overwrite)


if __name__ == "__main__":
    main()
