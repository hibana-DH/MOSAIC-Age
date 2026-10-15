"""Fit the primary hierarchy from supplied development data."""
from pathlib import Path
from datetime import datetime
import argparse
import json
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
PRIMARY = ROOT / "mosaic_age/primary"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fresh", action="store_true",
                        help="Preserve existing posterior caches and sample again.")
    parser.add_argument("--sensitivities", action="store_true",
                        help="Also refit mapping, quality and metal-transfer sensitivities.")
    parser.add_argument("--dry-run", action="store_true",
                        help="Print the workflow without changing files.")
    args = parser.parse_args()
    plan = [
        ROOT / "mosaic_age/multidomain/run_baseline.py",
        PRIMARY / "prepare_inputs.py", PRIMARY / "run_bayesian.py",
        PRIMARY / "evaluate_bayesian.py",
        ROOT / "mosaic_age/holdout/rebuild_holdout.py",
        ROOT / "mosaic_age/holdout/score_holdout.py",
    ]
    if args.sensitivities:
        plan.append(ROOT / "mosaic_age/evaluation/run_sensitivity_fits.py")
    plan.extend([
        ROOT / "mosaic_age/evaluation/compute_metrics.py",
        ROOT / "mosaic_age/evaluation/paired_diagnostics.py",
        ROOT / "mosaic_age/auxiliary/verify_models.py",
    ])
    if args.dry_run:
        print(json.dumps({"fresh_sampling": args.fresh,
                          "scripts": [p.relative_to(ROOT).as_posix() for p in plan],
                          "verification": "python verify.py --refit"}, indent=2))
        return
    if args.fresh:
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        for base in [PRIMARY / "outputs/bayesian",
                     ROOT / "mosaic_age/evaluation/outputs/fits"]:
            if base.exists():
                for path in base.rglob("posterior.nc"):
                    path.resolve().relative_to(ROOT.resolve())
                    path.rename(path.with_name(f"posterior.before_refit_{stamp}.nc"))
    for path in plan:
        if path.name == "score_holdout.py":
            shutil.copyfile(PRIMARY / "outputs/bayesian/frozen_runtime_parameters.json",
                            ROOT / "mosaic_age/holdout/source_data/frozen_primary_runtime_parameters.json")
        subprocess.run([sys.executable, str(path)], cwd=ROOT, check=True)
    subprocess.run([sys.executable, str(ROOT / "verify.py"), "--refit"],
                   cwd=ROOT, check=True)
    print("Refitting completed. New estimates may differ from the released reference.")


if __name__ == "__main__":
    main()
