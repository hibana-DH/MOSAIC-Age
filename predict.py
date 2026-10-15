"""Apply the released P1 reference to a CSV of measured anchors."""
from pathlib import Path
import argparse
import pandas as pd
from mosaic_age import predict


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("predictions.csv"))
    parser.add_argument("--interval", choices=["primary", "new_program"], default="primary")
    args = parser.parse_args()
    frame = pd.read_csv(args.input, dtype={"id": str})
    required = {"id", "time_day", "anchor_time_day", "anchor_balance"}
    if not required.issubset(frame):
        raise ValueError("Required columns: " + ", ".join(sorted(required)))
    if frame.id.isna().any() or frame.id.duplicated().any():
        raise ValueError("Input identifiers must be nonmissing and unique.")
    point, lower, upper = predict(
        frame.time_day, frame.anchor_balance, frame.anchor_time_day,
        ids=frame.id, interval=args.interval)
    frame["predicted_balance"] = point
    frame["lower90"] = lower
    frame["upper90"] = upper
    args.output.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(args.output, index=False)
    print(f"Saved {len(frame)} predictions to {args.output}")


if __name__ == "__main__":
    main()
