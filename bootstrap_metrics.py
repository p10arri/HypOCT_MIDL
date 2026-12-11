"""
Bootstrap confidence intervals and paired p-values for BA, macro-F1 and macro OvR ROC AUC.

Input: one .npz per (model, dataset) with
    y_true : (N,)   int class labels of the test split
    y_prob : (N, C) predicted class probabilities (softmax outputs)
Save these from your evaluation loop, e.g.
    np.savez("preds/HypViT_OCTDL.npz", y_true=y_true, y_prob=y_prob)

Usage:
    python bootstrap_metrics.py --preds preds --datasets Kermany OCTDL 9C \
        --models SupervisedE2E RETFound SimCLR SphViT HypViT \
        --reference HypViT --n-boot 100 --out bootstrap_results.csv
"""
import argparse
import os

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score, f1_score, roc_auc_score


def metrics(y_true, y_prob):
    y_pred = y_prob.argmax(1)
    n_classes = y_prob.shape[1]
    return {
        "BA": balanced_accuracy_score(y_true, y_pred),
        "F1": f1_score(y_true, y_pred, average="macro", labels=np.arange(n_classes), zero_division=0),
        "AUC": roc_auc_score(y_true, y_prob, multi_class="ovr", average="macro", labels=np.arange(n_classes)),
    }


def stratified_indices(y_true, n_boot, seed):
    """Resample with replacement *within each class*, so every class is present
    in every replicate (otherwise macro AUC can be undefined for rare classes)."""
    rng = np.random.default_rng(seed)
    by_class = [np.flatnonzero(y_true == c) for c in np.unique(y_true)]
    return [np.concatenate([rng.choice(ix, size=len(ix), replace=True) for ix in by_class])
            for _ in range(n_boot)]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--preds", required=True)
    p.add_argument("--datasets", nargs="+", required=True)
    p.add_argument("--models", nargs="+", required=True)
    p.add_argument("--reference", required=True, help="model every other model is tested against")
    p.add_argument("--n-boot", type=int, default=100)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="bootstrap_results.csv")
    a = p.parse_args()

    rows = []
    for ds in a.datasets:
        data = {m: np.load(os.path.join(a.preds, f"{m}_{ds}.npz")) for m in a.models}
        y_true = data[a.models[0]]["y_true"]
        for m in a.models:  # all models must be scored on the same test images in the same order
            assert np.array_equal(data[m]["y_true"], y_true), f"{m}/{ds}: test labels differ"

        # SAME resampled indices for every model -> paired bootstrap
        idx_list = stratified_indices(y_true, a.n_boot, a.seed)
        point = {m: metrics(y_true, data[m]["y_prob"]) for m in a.models}
        boot = {m: pd.DataFrame([metrics(y_true[ix], data[m]["y_prob"][ix]) for ix in idx_list])
                for m in a.models}

        for m in a.models:
            for k in ["BA", "F1", "AUC"]:
                b = boot[m][k].to_numpy()
                row = dict(dataset=ds, model=m, metric=k, value=point[m][k], std=b.std(ddof=1),
                           ci_low=np.percentile(b, 2.5), ci_high=np.percentile(b, 97.5))
                if m != a.reference:
                    d = b - boot[a.reference][k].to_numpy()  # paired differences
                    # two-sided bootstrap p-value: how often does the difference cross 0?
                    pval = 2 * min((d <= 0).mean(), (d >= 0).mean())
                    row["p_vs_ref"] = min(1.0, max(pval, 1 / a.n_boot))  # floor: can't resolve below 1/B
                rows.append(row)

    df = pd.DataFrame(rows)
    df.to_csv(a.out, index=False)
    with pd.option_context("display.width", 200, "display.precision", 3):
        print(df.to_string(index=False))


if __name__ == "__main__":
    main()