"""Reproduce numerical results from source tables and released primary parameters."""
from pathlib import Path
import os
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parent


def run_script(relative):
    logs = ROOT / "results/logs"
    logs.mkdir(parents=True, exist_ok=True)
    path = ROOT / relative
    log = logs / (path.parent.name + "_" + path.stem + ".txt")
    env = os.environ.copy()
    env["PYTHONIOENCODING"] = "utf-8"
    with log.open("w", encoding="utf-8") as stream:
        result = subprocess.run([sys.executable, str(path)], cwd=ROOT, env=env,
                                stdout=stream, stderr=subprocess.STDOUT)
    if result.returncode:
        print(log.read_text("utf-8"), file=sys.stderr)
        raise SystemExit(result.returncode)
    print("PASS " + path.relative_to(ROOT).as_posix(), flush=True)


def main():
    run_script("mosaic_age/multidomain/run_baseline.py")
    run_script("mosaic_age/primary/prepare_inputs.py")
    run_script("mosaic_age/primary/evaluate_saved.py")
    shutil.copyfile(
        ROOT / "mosaic_age/primary/outputs/bayesian/frozen_runtime_parameters.json",
        ROOT / "mosaic_age/holdout/source_data/frozen_primary_runtime_parameters.json")
    for name in [
        "mosaic_age/holdout/rebuild_holdout.py",
        "mosaic_age/holdout/score_holdout.py",
        "mosaic_age/evaluation/compute_metrics.py",
        "mosaic_age/evaluation/paired_diagnostics.py",
        "mosaic_age/auxiliary/verify_models.py",
        "verify.py",
    ]:
        run_script(name)
    print("Numerical reproduction completed. See results/verification.json.")


if __name__ == "__main__":
    main()
