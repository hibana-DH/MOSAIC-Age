"""User interface for fixed-anchor P1 predictions."""
from pathlib import Path
import json
import numpy as np
from .primary.p1_bayesian_runtime import prediction, MAIN, SENS


def role_balance(labile, stable):
    """Return sqrt(0.5) * ln(L/S) for positive, commensurate role totals."""
    labile, stable = np.broadcast_arrays(
        np.asarray(labile, float), np.asarray(stable, float))
    if (not np.isfinite(labile).all() or not np.isfinite(stable).all()
            or np.any(labile <= 0) or np.any(stable <= 0)):
        raise ValueError("Role totals must be finite and strictly positive.")
    return np.sqrt(0.5) * np.log(labile / stable)


def predict(times, anchors, anchor_times=0.0, *, ids=None,
            interval="primary", parameters=None, seed=20260919):
    """Predict a dimensionless P1 balance conditional on measured anchors.

    Times are absolute calendar days. Stable identifiers make the Monte Carlo
    intervals reproducible and invariant to input row order. Primary intervals
    use 4,000 posterior-summary Normal draws. The new-program sensitivity uses
    8,000 draws and the specified Normal(0, 0.25) random-slope distribution.
    Anchor measurement uncertainty is not propagated.
    """
    t, z0, t0 = np.broadcast_arrays(np.asarray(times, float),
                                    np.asarray(anchors, float),
                                    np.asarray(anchor_times, float))
    if not all(np.isfinite(x).all() for x in (t, z0, t0)):
        raise ValueError("Times and anchors must be finite.")
    if np.any(t < t0) or np.any(t0 < 0):
        raise ValueError("Prediction requires t >= t0 >= 0 calendar days.")
    if interval not in ("primary", "new_program"):
        raise ValueError("interval must be 'primary' or 'new_program'.")
    if ids is None:
        ids = [f"{a:.17g}|{b:.17g}|{c:.17g}"
               for a, b, c in zip(t.flat, z0.flat, t0.flat)]
    else:
        ids = [str(v) for v in ids]
    if len(ids) != t.size:
        raise ValueError("One identifier is required per prediction.")
    if parameters is None:
        path = Path(__file__).resolve().parent / "primary/outputs/bayesian/frozen_runtime_parameters.json"
        parameters = json.loads(path.read_text("utf-8"))
    elif isinstance(parameters, (str, Path)):
        parameters = json.loads(Path(parameters).read_text("utf-8"))
    return prediction(parameters, t, z0, t0, ids,
                      mode=MAIN if interval == "primary" else SENS, seed=seed)
