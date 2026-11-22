"""Run scratch, frozen-encoder and full-fine-tuning disease transfer experiments."""
import argparse
import json

from epipred.transfer_training import run_transfer_experiments


def main():
    argparse.ArgumentParser(description=__doc__).parse_args()
    result = run_transfer_experiments()
    print(json.dumps(result, indent=2, ensure_ascii=False, default=str))


if __name__ == "__main__":
    main()
