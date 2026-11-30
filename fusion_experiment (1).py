"""
Multi-view fusion robustness experiment (Section VI of the paper).

Dataset: UCI optical handwritten digits (1,797 images, 8x8, 10 classes), bundled with scikit-learn.
Two heterogeneous views are built from each image:
  View A (appearance): the 64 raw pixel intensities.
  View B (structure):  row/column projection profiles, gradient-orientation histogram,
                       zoning sums, centroid and ink count (31 shape descriptors).
Compared: unimodal A, unimodal B, early fusion, late fusion (mean),
confidence-weighted late fusion, and early fusion trained with modality-level noise.
Robustness: Gaussian noise of increasing strength is added to View A at test time only.
Evaluation: stratified 5-fold cross-validation, repeated over 3 seeds.

Run:  python fusion_experiment.py results.json
"""
import json, sys
import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.metrics import accuracy_score


def structural_view(images):
    feats = []
    for img in images:
        rows = img.sum(axis=1)                      # 8 row profile
        cols = img.sum(axis=0)                      # 8 column profile
        gy, gx = np.gradient(img)
        mag = np.hypot(gx, gy)
        ang = (np.arctan2(gy, gx) + np.pi) % np.pi  # unsigned orientation
        hist, _ = np.histogram(ang, bins=8, range=(0, np.pi), weights=mag)
        zones = img.reshape(2, 4, 2, 4).sum(axis=(1, 3)).ravel()  # 2x2 zoning
        ys, xs = np.nonzero(img > 4)
        cy, cx = (ys.mean(), xs.mean()) if len(ys) else (3.5, 3.5)
        feats.append(np.concatenate([rows, cols, hist, zones, [cy, cx, (img > 4).sum()]]))
    return np.array(feats)


def model():
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000, C=1.0))


def run(noise_levels=(0, 2, 4, 6, 8), seeds=(0, 1, 2)):
    d = load_digits()
    XA = d.data
    XB = structural_view(d.images)
    y = d.target
    methods = ["Unimodal A (pixels)", "Unimodal B (structure)", "Early fusion",
               "Late fusion (mean)", "Late fusion (confidence-weighted)",
               "Early fusion + modality-noise training"]
    res = {m: {s: [] for s in noise_levels} for m in methods}
    for seed in seeds:
        rng = np.random.default_rng(seed)
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
        for tr, te in skf.split(XA, y):
            mA, mB, mE = model(), model(), model()
            mA.fit(XA[tr], y[tr]); mB.fit(XB[tr], y[tr])
            mE.fit(np.hstack([XA[tr], XB[tr]]), y[tr])
            # robustness-aware training: augment each training sample with a copy whose
            # View A is corrupted by noise drawn uniformly from the tested range
            sd = rng.uniform(0, 8, size=(len(tr), 1))
            XA_aug = np.vstack([XA[tr], XA[tr] + rng.normal(0, 1, XA[tr].shape) * sd])
            mR = model(); mR.fit(np.hstack([XA_aug, np.vstack([XB[tr], XB[tr]])]), np.concatenate([y[tr], y[tr]]))
            for s in noise_levels:
                XA_te = XA[te] + rng.normal(0, s, XA[te].shape) if s else XA[te]
                pA = mA.predict_proba(XA_te); pB = mB.predict_proba(XB[te])
                pE = mE.predict_proba(np.hstack([XA_te, XB[te]]))
                cA = pA.max(1, keepdims=True); cB = pB.max(1, keepdims=True)
                pW = (cA * pA + cB * pB) / (cA + cB)
                preds = {methods[0]: pA, methods[1]: pB, methods[2]: pE,
                         methods[3]: (pA + pB) / 2, methods[4]: pW,
                         methods[5]: mR.predict_proba(np.hstack([XA_te, XB[te]]))}
                for m, p in preds.items():
                    res[m][s].append(accuracy_score(y[te], p.argmax(1)))
    out = {"n_samples": int(len(y)), "n_classes": 10, "view_A_dims": int(XA.shape[1]),
           "view_B_dims": int(XB.shape[1]), "runs_per_cell": len(seeds) * 5, "results": []}
    for m in methods:
        for s in noise_levels:
            a = np.array(res[m][s])
            out["results"].append({"method": m, "noise_sd": s,
                                   "acc_mean": round(float(a.mean()) * 100, 2),
                                   "acc_sd": round(float(a.std(ddof=1)) * 100, 2)})
    return out


if __name__ == "__main__":
    out = run()
    json.dump(out, open(sys.argv[1] if len(sys.argv) > 1 else "results.json", "w"), indent=1)
    for r in out["results"]:
        print(f'{r["method"]:40s} noise={r["noise_sd"]}  {r["acc_mean"]:6.2f} ± {r["acc_sd"]:.2f}')
