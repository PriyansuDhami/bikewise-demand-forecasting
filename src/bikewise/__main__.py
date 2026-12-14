import argparse
from pathlib import Path
from .data import download
from .pipeline import run


def main():
    parser = argparse.ArgumentParser(description="BikeWise: leakage-aware 24-hour-ahead demand forecasting")
    sub = parser.add_subparsers(dest="command", required=True)
    d = sub.add_parser("download", help="Download and attribute the public UCI dataset")
    d.add_argument("--directory", type=Path, default=Path("data/raw"))
    r = sub.add_parser("run", help="Fit, select on validation, and report held-out results")
    r.add_argument("--data", type=Path, default=Path("data/raw/hour.csv"))
    r.add_argument("--output", type=Path, default=Path("reports"))
    args = parser.parse_args()
    if args.command == "download":
        print(download(args.directory))
    else:
        result = run(args.data, args.output)
        print("Selected:", result["selected_on_validation_mae"])
        print("Test MAE:", round(result["test"]["model"]["mae"], 3))
        print("MAE reduction vs seasonal naive:", round(result["test_mae_reduction_vs_seasonal_pct"], 2), "%")


if __name__ == "__main__":
    main()
