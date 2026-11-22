"""Train and evaluate Random Forest and XGBoost baselines."""
import argparse
import json

from epipred.training import run_baseline_experiments


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default=None, help="Ruta opcional al CSV país-setmana.")
    parser.add_argument("--skip-loro", action="store_true", help="Omet l'avaluació geogràfica LORO.")
    args = parser.parse_args()
    result = run_baseline_experiments(args.dataset, run_loro=not args.skip_loro)
    print(json.dumps(result, indent=2, ensure_ascii=False, default=str))


if __name__ == "__main__":
    main()
