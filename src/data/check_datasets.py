"""
Sanity checks for processed datasets.
"""
import argparse
import os
import traceback
from collections import Counter

import pandas as pd
import torch
from loguru import logger

from src.data.builders import BUILDERS
from src.data.datasets import LOADERS
from src.data.paths import PROCESSED_DATA_DIR
from src.utils.enums import DatasetSplit

GROUP_COLUMN = {"nineclasses": "FileSetId", "kermany": "PatientID", "octdl": "PatientID"}

FAILURES: list = []


def check(cond: bool, msg: str) -> bool:
    """Log the result; record failures instead of stopping."""
    if cond:
        logger.info(f"  ok    {msg}")
    else:
        logger.error(f"  FAIL  {msg}")
        FAILURES.append(msg)
    return cond


def section(title: str) -> None:
    logger.info("-" * 60)
    logger.info(title)


def run_step(title: str, fn, *args):
    """Run one group of checks; an unexpected exception counts as a failure, not a crash."""
    try:
        return fn(*args)
    except Exception as e:
        logger.error(f"  FAIL  {title} crashed: {type(e).__name__}: {e}")
        logger.debug(traceback.format_exc())
        FAILURES.append(f"{title} crashed: {type(e).__name__}: {e}")
        return None


def check_files(name: str, base_dir) -> dict:
    section(f"Files in {base_dir}")
    loader_cls = LOADERS[name]
    dfs = {}
    for split in DatasetSplit:
        csv = base_dir / f"{split.value}.csv"
        if not check(csv.exists(), f"{csv.name} exists"):
            continue
        df = pd.read_csv(csv)
        dfs[split] = df

        names = {}
        for lbl, n in sorted(Counter(df["label_int"].astype(int)).items()):
            try:
                names[loader_cls.label_enum(lbl).name] = n
            except ValueError:
                names[f"?{lbl}"] = n
        logger.info(f"  {split.value:>5}: {len(df):>6} images | {names}")

        missing = int((~df["img"].map(os.path.exists)).sum())
        check(missing == 0, f"{split.value}: all .npz files present ({missing} missing)")
    return dfs


def check_leakage(name: str, dfs: dict) -> None:
    col = GROUP_COLUMN[name]
    section(f"Leakage ({col} shared between splits)")
    ids = {s: set(df[col].dropna().astype(str)) - {""} for s, df in dfs.items()}
    if not any(ids.values()):
        logger.warning(f"  !!    no {col} values available - leakage check skipped")
        return
    for a, b in [(DatasetSplit.TRAIN, DatasetSplit.VAL), (DatasetSplit.TRAIN, DatasetSplit.TEST),
                 (DatasetSplit.VAL, DatasetSplit.TEST)]:
        if a not in ids or b not in ids:
            continue
        shared = ids[a] & ids[b]
        msg = f"{a.value}/{b.value}: {len(shared)} shared of {len(ids[a])} / {len(ids[b])}"
        if name.startswith("nineclasses") and shared:
            # nine-classes is split per volume, not per patient: report, don't fail
            logger.warning(f"  !!    {msg} (split is per row of the raw CSV)")
        else:
            check(not shared, msg)


def check_samples(name: str, base_dir) -> None:
    section("Loading samples and one batch")
    loader = LOADERS[name](base_dir=base_dir, num_workers=0, batch_size=2, drop_last=False)
    train_ds, val_ds, test_ds = loader.build_datasets()

    for split, ds in [("train", train_ds), ("val", val_ds), ("test", test_ds)]:
        if len(ds) == 0:
            logger.warning(f"  !!    {split} is empty")
            continue
        try:
            sample = ds[0]
        except Exception as e:
            check(False, f"{split}[0] loads ({type(e).__name__}: {e})")
            continue
        x = sample["img"]
        check(not torch.isnan(x).any().item(),
              f"{split}[0]: shape={tuple(x.shape)} range=[{x.min():.3f}, {x.max():.3f}] label={sample['label'].item()}")

    batch = next(iter(loader.build_dataloaders()[0]))
    imgs = batch["img"]
    shape = tuple(imgs.shape) if torch.is_tensor(imgs) else [tuple(v.shape) for v in imgs]
    check(True, f"train batch: img={shape} labels={batch['label'].tolist()}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", required=True, choices=list(LOADERS))
    parser.add_argument("--test", action="store_true", help="check the <name>_TEST subset")
    args = parser.parse_args()

    folder = BUILDERS[args.dataset][0].name + ("_TEST" if args.test else "")
    base_dir = PROCESSED_DATA_DIR / folder

    dfs = run_step("file checks", check_files, args.dataset, base_dir) or {}
    run_step("leakage check", check_leakage, args.dataset, dfs)
    if len(dfs) == len(DatasetSplit):  # loaders need all three CSVs
        run_step("sample/batch check", check_samples, args.dataset, base_dir)
    else:
        logger.warning("  !!    skipping loader checks: not all split CSVs exist")

    section("SUMMARY")
    if FAILURES:
        for msg in FAILURES:
            logger.error(f"  FAIL  {msg}")
        logger.error(f"{len(FAILURES)} check(s) failed")
        raise SystemExit(1)
    logger.info("ALL CHECKS PASSED")


if __name__ == "__main__":
    main()
