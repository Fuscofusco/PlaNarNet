#!/usr/bin/env python3
"""
This writes a small example grid to `configs.jsonl` in the current directory.
"""
import argparse
import json
import itertools
import os
import numpy as np


def make_default_grid():
    input_size = 4 * 3
    output_size = 1

    grid = {
        "learning_rate": [0.001],
        "epochs": [500],
        "batch_size": [512],
        "val_interval": [10],
        "hidden_templates": [
            [32, 64, 32],
            [64, 128, 64],
            [128, 256, 128],
            [64, 128, 128, 64],
            [32, 64, 128, 64, 32],
        ],
        "training_fraction": [0.8],
    }

    configs = []
    for lr, ep, bs, vi, hid, train_frac in itertools.product(
        grid["learning_rate"], grid["epochs"], grid["batch_size"], grid["val_interval"], grid["hidden_templates"], grid["training_fraction"]
    ):
        # generate a fresh random seed for each config
        seed = int(np.random.randint(0, 100))
        layers = [input_size] + hid + [output_size]
        cfg = {
            "learning_rate": lr,
            "epochs": ep,
            "random_seed": seed,
            "layers": layers,
            "train_frac": train_frac,
            "val_frac": 1 - train_frac,
            "shuffle": True,
            "threshold": 0.5,
            "batch_size": bs,
            "val_interval": vi,
        }
        configs.append(cfg)
    return configs


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="configs.jsonl", help="Output JSONL file")
    args = parser.parse_args()

    configs = make_default_grid()
    os.makedirs(os.path.dirname(os.path.abspath(args.output)) or ".", exist_ok=True)
    with open(args.output, "w") as fh:
        for c in configs:
            fh.write(json.dumps(c) + "\n")

    print(f"Wrote {len(configs)} configs to {args.output}")


if __name__ == "__main__":
    main()