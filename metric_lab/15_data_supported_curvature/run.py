"""Lab 15 I/O entry point."""
import argparse
import os

for variable in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[variable] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

from dsc.common import DEFAULT_OUT
from dsc.prepare import prepare


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["prepare"])
    parser.add_argument("--source-root", required=True)
    parser.add_argument("--output-root", default=DEFAULT_OUT)
    args = parser.parse_args()
    prepare(args.source_root, args.output_root)


if __name__ == "__main__":
    main()
