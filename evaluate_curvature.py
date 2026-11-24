"""
Evaluate the hyperbolic curvature sweep (bin/run_curvature_sweep.sh), together with the
standard hyperbolic models of the main experiment, which were trained with c = 0.1.

    python evaluate_curvature.py                           # sweep + standard (c = 0.1) models
    python evaluate_curvature.py --only-standard           # only the standard c = 0.1 models
    python evaluate_curvature.py --no-standard             # only the sweep models
    python evaluate_curvature.py --datasets kermany octdl  # only these evaluation datasets
    python evaluate_curvature.py --curvatures 0.01 0.5     # only these curvatures (0.1 = standard models)
    python evaluate_curvature.py --models RETFound         # substring match on the model name
    python evaluate_curvature.py --plots-only              # only rebuild tables + plots from the CSV

Reuses evaluate.py (same metrics, calibration, per-model plots); only the folder parsing and
the output location differ, so results/evaluation/ (main experiments) is left untouched.

    folder in checkpoints/                              model name                 group
    HypViT_c<c>_OCTHeavy_<pre>_LINEVAL_<ds>_<aug>       HypViT-c<c>-pre-<pre>      HypViT-pre-<pre>
    HypRETFound_c<c>_LINEVAL_<ds>_<aug>                 RETFound-c<c>-Hyp          RETFound-Hyp
    HypViT_OCTHeavy_<pre>_LINEVAL_<ds>_<aug>            HypViT-c0.1-pre-<pre>      HypViT-pre-<pre>   (standard)
    RETFound_Hyp_LINEVAL_<ds>_<aug>                     RETFound-c0.1-Hyp          RETFound-Hyp       (standard)

The curvature of the standard models is set with --standard-curvature (default 0.1) and checked
against the curvature saved in each run's .hydra/config.yaml.

Outputs (in results/evaluation_curvature/):
    evaluation_summary.csv           one row per (model, dataset), with 'curvature', 'group' and
                                     'standard' columns
    curvature_<metric>.csv           (group, dataset) x curvature table, ready for the paper
    plots/curvature_<metric>.png     metric vs curvature, one panel per dataset (standard model = star)
    plots/<dataset>/roc_auc_comparison_<group>.png   per-class ROC AUC, one bar per curvature
    plots/<dataset>/<model>/         embeddings, confusion matrix, per-class ROC AUC
Exit code 1 if any model failed.
"""
import argparse
import math
import re
import sys
from pathlib import Path
from typing import List, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from loguru import logger

import evaluate as ev

EVAL_DIR = Path("results/evaluation_curvature")
SUMMARY_CSV = EVAL_DIR / "evaluation_summary.csv"
PLOTS_DIR = EVAL_DIR / "plots"
CURVE_METRICS = ["roc_auc", "balanced_accuracy", "f1_macro", "accuracy"]
GROUP_FILE = {"HypViT-pre-nineclasses": "pre-nineclasses", "HypViT-pre-kermany": "pre-kermany",
              "RETFound-Hyp": "retfound"}
# only these groups go into tables and plots (e.g. the standard HypViT-pre-octdl run is left out),
# with a fixed colour each so the panels and the legend match
GROUP_COLOR = {"HypViT-pre-kermany": "tab:blue", "HypViT-pre-nineclasses": "tab:orange",
               "RETFound-Hyp": "tab:green"}

# evaluate.run_evaluation() writes to these module globals -> redirect them
ev.EVAL_DIR, ev.SUMMARY_CSV, ev.PLOTS_DIR = EVAL_DIR, SUMMARY_CSV, PLOTS_DIR

STANDARD_C = 0.1  # set from --standard-curvature in main()

_DS = "|".join(ev.DATASETS)
_C = r"(?P<c>[0-9]*\.?[0-9]+)"
_TAIL = rf"_LINEVAL_(?P<ds>{_DS})_(?P<aug>[A-Za-z0-9]+)$"
# curvature sweep
RE_HYPVIT_C = re.compile(rf"^HypViT_c{_C}_OCTHeavy_(?P<pre>{_DS}){_TAIL}")
RE_RETFOUND_C = re.compile(rf"^HypRETFound_c{_C}{_TAIL}")
# standard hyperbolic models of the main experiment (c = STANDARD_C)
RE_HYPVIT_STD = re.compile(rf"^HypViT_OCTHeavy_(?P<pre>{_DS}){_TAIL}")
RE_RETFOUND_STD = re.compile(rf"^RETFound_Hyp{_TAIL}")


def is_standard(experiment: str) -> bool:
    return bool(RE_HYPVIT_STD.match(experiment) or RE_RETFOUND_STD.match(experiment))


def curvature_of(experiment: str) -> float:
    m = RE_HYPVIT_C.match(experiment) or RE_RETFOUND_C.match(experiment)
    if m:
        return float(m["c"])
    return STANDARD_C if is_standard(experiment) else math.nan


def c_label(c: float) -> str:
    return f"{c:g}" if c >= 1 or c == 0 else str(c)  # 0.1 -> "0.1", 1.0 -> "1"


def parse_curvature_experiment(name: str) -> Optional[ev.ModelRun]:
    """Folder name -> ModelRun, or None if it is not a hyperbolic linear-eval run of interest."""
    m = RE_HYPVIT_C.match(name)
    if m:
        return ev.ModelRun(f"HypViT-c{m['c']}-pre-{m['pre']}", m["ds"], name, "linear_eval",
                           family="HypViT", pretrain_dataset=m["pre"])
    m = RE_RETFOUND_C.match(name)
    if m:
        return ev.ModelRun(f"RETFound-c{m['c']}-Hyp", m["ds"], name, "linear_eval",
                           family="RETFound", pretrain_dataset="retfound")
    m = RE_HYPVIT_STD.match(name)
    if m:
        return ev.ModelRun(f"HypViT-c{STANDARD_C}-pre-{m['pre']}", m["ds"], name, "linear_eval",
                           family="HypViT", pretrain_dataset=m["pre"])
    m = RE_RETFOUND_STD.match(name)
    if m:
        return ev.ModelRun(f"RETFound-c{STANDARD_C}-Hyp", m["ds"], name, "linear_eval",
                           family="RETFound", pretrain_dataset="retfound")
    return None


def check_standard_curvature(run: ev.ModelRun):
    """Warn if the curvature saved in the run's config differs from --standard-curvature."""
    try:
        ev.register_custom_resolvers()
        cfg, _ = ev.load_run_config(run.checkpoint)
        saved = cfg.space.get("curvature", None) if cfg is not None else None
    except Exception as e:
        logger.warning(f"[{run.display_name}] could not read the curvature from its config: {e}")
        return
    if saved is None:
        logger.warning(f"[{run.display_name}] no space.curvature in its config, assuming c={STANDARD_C}")
    elif not math.isclose(float(saved), STANDARD_C):
        logger.warning(f"[{run.display_name}] config says curvature={saved}, but it is reported as "
                       f"c={STANDARD_C} (--standard-curvature)")


def sweep_runs(datasets: List[str], curvatures: Optional[List[float]] = None,
               standard: str = "include") -> List[ev.ModelRun]:
    """standard: 'include' (sweep + standard), 'only' (standard only), 'exclude' (sweep only)."""
    runs = []
    if ev.RESULTS_ROOT.is_dir():
        for d in ev.RESULTS_ROOT.iterdir():
            run = parse_curvature_experiment(d.name) if d.is_dir() else None
            if run is None or run.dataset not in datasets:
                continue
            std = is_standard(d.name)
            if (standard == "only" and not std) or (standard == "exclude" and std):
                continue
            if curvatures and not any(math.isclose(curvature_of(d.name), c) for c in curvatures):
                continue
            runs.append(run)
    return sorted(runs, key=lambda r: (ev.DATASETS.index(r.dataset), r.family != "HypViT",
                                       r.pretrain_dataset, curvature_of(r.experiment)))


def group_of(row) -> str:
    return "RETFound-Hyp" if row["family"] == "RETFound" else f"HypViT-pre-{row['pretrain_dataset']}"


def add_curvature_columns() -> Optional[pd.DataFrame]:
    if not SUMMARY_CSV.exists():
        return None
    df = pd.read_csv(SUMMARY_CSV)
    df["curvature"] = df["experiment_name"].map(curvature_of)
    df["standard"] = df["experiment_name"].map(is_standard)
    df["group"] = df.apply(group_of, axis=1)
    df.to_csv(SUMMARY_CSV, index=False)
    return df


def write_curvature_tables(df: pd.DataFrame):
    for metric in [m for m in ev.TABLE_METRICS if m in df.columns]:
        table = df.pivot_table(index=["group", "dataset"], columns="curvature", values=metric)
        table.round(4).to_csv(EVAL_DIR / f"curvature_{metric}.csv")
        if metric in CURVE_METRICS:
            logger.info(f"\n{metric}:\n{table.round(4)}")


def plot_curvature_curves(df: pd.DataFrame):
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    datasets = [d for d in ev.DATASETS if d in set(df["dataset"])]
    for metric in [m for m in CURVE_METRICS if m in df.columns]:
        fig, axes = plt.subplots(1, len(datasets), figsize=(5 * len(datasets), 4), squeeze=False, sharey=True)
        for ax, ds in zip(axes[0], datasets):
            for group, g in df[df["dataset"] == ds].groupby("group"):
                g = g.sort_values("curvature")
                line, = ax.plot(g["curvature"], g[metric], marker="o", label=group,
                                color=GROUP_COLOR.get(group))
                std = g[g["standard"]]
                if not std.empty:  # standard model of the main experiment
                    ax.plot(std["curvature"], std[metric], marker="*", markersize=14, linestyle="none",
                            color=line.get_color(), markeredgecolor="black")
            ax.axvline(STANDARD_C, color="grey", linestyle=":", linewidth=1)
            ax.set_xscale("log")
            ax.set_title(ds)
            ax.set_xlabel(f"curvature c  (★ = standard model, c = {STANDARD_C})")
            ax.grid(alpha=0.3)
        axes[0][0].set_ylabel(metric)
        axes[0][-1].legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(PLOTS_DIR / f"curvature_{metric}.png", dpi=150)
        plt.close(fig)


def class_auc_columns(sub: pd.DataFrame) -> List[str]:
    """Per-class ROC AUC columns (roc_auc_<class>) that have values for this dataset, sorted by class."""
    return sorted(c for c in sub.columns
                  if c.startswith("roc_auc_") and sub[c].notna().any())


def plot_roc_comparisons(df: pd.DataFrame):
    """Per-class ROC AUC bar plot per (dataset, group), one bar per curvature, built from the CSV
    (so it always contains every evaluated model, also after --only-standard)."""
    for ds in [d for d in ev.DATASETS if d in set(df["dataset"])]:
        for group, g in df[df["dataset"] == ds].groupby("group"):
            g = g.sort_values("curvature")
            cols = class_auc_columns(g)
            if len(g) < 2 or not cols:
                continue
            classes = [c[len("roc_auc_"):] for c in cols]
            x = np.arange(len(classes))
            width = 0.8 / len(g)
            colors = plt.cm.viridis(np.linspace(0, 0.9, len(g)))
            fig, ax = plt.subplots(figsize=(max(8, 1.4 * len(classes) + 3), 5))
            for i, (_, row) in enumerate(g.iterrows()):
                values = row[cols].astype(float).values
                label = f"c = {c_label(row['curvature'])}" + (" (standard)" if row["standard"] else "")
                bars = ax.bar(x + (i - (len(g) - 1) / 2) * width, values, width, label=label,
                              color=colors[i], edgecolor="black" if row["standard"] else "none",
                              hatch="//" if row["standard"] else None)
                for b, v in zip(bars, values):
                    if not np.isnan(v):
                        ax.text(b.get_x() + b.get_width() / 2, v + 0.005, f"{v:.2f}",
                                ha="center", va="bottom", fontsize=7, rotation=90)
            ax.set_xticks(x)
            ax.set_xticklabels(classes, rotation=20)
            ax.set_ylim(0, 1.12)
            ax.set_ylabel("ROC AUC")
            ax.set_title(f"Per-class ROC AUC - {ds} ({group})")
            ax.legend(fontsize=8, bbox_to_anchor=(1.01, 1), loc="upper left")
            ax.grid(axis="y", alpha=0.3)
            fig.tight_layout()
            out = PLOTS_DIR / ds / f"roc_auc_comparison_{GROUP_FILE.get(group, group)}.png"
            out.parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(out, dpi=150)
            plt.close(fig)


def main():
    global STANDARD_C
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--datasets", nargs="+", default=ev.DATASETS, choices=ev.DATASETS)
    parser.add_argument("--curvatures", nargs="+", type=float, default=None)
    parser.add_argument("--models", nargs="+", default=None, help="only model names containing one of these")
    parser.add_argument("--device", default=None, help="override the device saved in each run's config")
    parser.add_argument("--plots-only", action="store_true", help="skip evaluation, rebuild tables/plots")
    parser.add_argument("--standard-curvature", type=float, default=0.1,
                        help="curvature the standard (main-experiment) hyperbolic models were trained with")
    std = parser.add_mutually_exclusive_group()
    std.add_argument("--only-standard", action="store_true",
                     help="evaluate only the standard models (c = --standard-curvature)")
    std.add_argument("--no-standard", action="store_true", help="evaluate only the curvature-sweep models")
    args = parser.parse_args()
    STANDARD_C = args.standard_curvature

    evaluated, skipped, failed = [], [], []
    if not args.plots_only:
        mode = "only" if args.only_standard else "exclude" if args.no_standard else "include"
        runs = sweep_runs(args.datasets, args.curvatures, standard=mode)
        if args.models:
            runs = [r for r in runs if any(s in r.model for s in args.models)]
        logger.info(f"Found {len(runs)} models to evaluate in {ev.RESULTS_ROOT}/ "
                    f"({sum(is_standard(r.experiment) for r in runs)} standard, c = {STANDARD_C})")
        if not runs:
            logger.error("Nothing to evaluate (no matching hyperbolic linear-eval folders found)")
            sys.exit(1)

        for run in runs:
            logger.info(f"{'=' * 20} {run.display_name} {'=' * 20}")
            if is_standard(run.experiment):
                check_standard_curvature(run)
            try:
                res = ev.run_evaluation(run, args.device)
            except Exception as e:
                logger.exception(f"[{run.display_name}] failed: {e}")
                failed.append(run.display_name)
                continue
            (evaluated if res else skipped).append(run.display_name)

    df = add_curvature_columns()
    if df is not None:
        other = sorted(set(df["group"]) - set(GROUP_COLOR))
        if other:
            logger.info(f"Left out of tables and plots (kept in the CSV): {', '.join(other)}")
        df = df[df["group"].isin(GROUP_COLOR)]
        write_curvature_tables(df)
        ev._safe("curvature curves", plot_curvature_curves, df)
        ev._safe("ROC AUC comparison plots", plot_roc_comparisons, df)

    logger.info(f"Evaluated {len(evaluated)}, skipped {len(skipped)}, failed {len(failed)}. Outputs in {EVAL_DIR}")
    if skipped:
        logger.warning("Skipped (no checkpoint/config): " + ", ".join(skipped))
    if failed:
        logger.error("Failed: " + ", ".join(failed))
        sys.exit(1)


if __name__ == "__main__":
    main()