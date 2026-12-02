"""
Re-use the 100-disease LODO run that already exists, so the full LODO only has
to train the remaining diseases (saves about 3 hours).

    python scripts/prefill_lodo.py

It reads results/<Dataset>/lodo/<method>_preds.npz (the old 100-disease run made
with --lodo-subset 100 --seed 0) and writes one checkpoint per disease to
results/<Dataset>/lodo_ckpt/<method>/<j>.npy, the cache read by run_lodo().
It checks that the stored labels match the data before writing anything.
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from drepo import data as D                                     # noqa: E402
from drepo.methods import METHODS                                # noqa: E402
from drepo.paths import RESULTS                                  # noqa: E402

for ds in ("F", "C"):
    data = D.load(ds)
    rng = np.random.default_rng(0)                    # same as runner.py with --seed 0
    subset = sorted(int(j) for j in rng.choice(data.n_diseases, 100, replace=False))
    for key in METHODS:
        f = RESULTS / data.name / "lodo" / f"{key}_preds.npz"
        if not f.exists():
            print(f"{data.name} {key}: no old LODO file, skipped")
            continue
        z = np.load(f)
        y, s = z["y"], z["s"]
        if len(y) != len(subset) * data.n_drugs:
            print(f"{data.name} {key}: {len(y)} rows, not a 100-disease run -> skipped")
            continue
        out = RESULTS / data.name / "lodo_ckpt" / key
        out.mkdir(parents=True, exist_ok=True)
        n = data.n_drugs
        for i, j in enumerate(subset):
            if not np.array_equal(y[i * n:(i + 1) * n], data.A[:, j]):
                sys.exit(f"STOP: labels of {data.name} disease {j} do not match. Do not prefill.")
        for i, j in enumerate(subset):
            np.save(out / f"{j}.npy", s[i * n:(i + 1) * n].astype(float))
        print(f"{data.name} {key}: prefilled {len(subset)} diseases -> {out}")
