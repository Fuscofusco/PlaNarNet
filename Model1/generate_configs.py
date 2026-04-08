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
        "learning_rate": [0.01],
        "epochs": [400, 500, 600],
        "batch_size": [4096, 8192, 16384],
        "val_interval": [5, 10, 15],
        "hidden_templates": [
            [256, 256, 256],
        ],
    }

    configs = []
    for lr, ep, bs, vi, hid in itertools.product(
        grid["learning_rate"], grid["epochs"], grid["batch_size"], grid["val_interval"], grid["hidden_templates"]
    ):
        # generate a fresh random seed for each config
        seed = int(np.random.randint(0, 100))
        layers = [input_size] + hid + [output_size]
        cfg = {
            "learning_rate": lr,
            "epochs": ep,
            "random_seed": seed,
            "layers": layers,
            "train_frac": 0.7,
            "val_frac": 0.15,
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
