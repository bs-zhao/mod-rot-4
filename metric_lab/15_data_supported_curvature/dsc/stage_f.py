"""Isolated preparation of a minimal F checkpoint. Never open an evaluation file."""
import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["OMP_NUM_THREADS"] = "1"
from pathlib import Path
import sys
from .common import sha
from .frozen_decoder import stage_checkpoint

if __name__ == "__main__":
    source, digest, checkpoint_digest, destination = sys.argv[1:]
    if sha(source) != digest:
        raise ValueError("Source Z/stimulus provenance changed")
    stage_checkpoint(source, checkpoint_digest, Path(destination))
