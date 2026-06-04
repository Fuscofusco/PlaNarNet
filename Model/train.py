#!/usr/bin/env python3
"""CLI trainer for PlanarSphericalNN.

Usage examples:
  python train.py --config-file configs.jsonl           # single-file config
  python train.py --config-json '{"learning_rate":0.001,...}'

This script loads the same CSV data used in the notebook, builds the MLP
structure from the config, trains the model and saves a results JSON.
"""
import argparse
import json
import os
import time
from datetime import datetime
from datetime import timedelta

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt
import seaborn as sns

import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.append(HERE)
from planar import PlanarSphericalNN


# This takes the list from the config and turns it into a dict with keys like "input", "layer_1", "layer_2", ..., "output"
def build_structure_from_layers(layers_list):
    # layers_list should be a list of ints including input and output sizes.
    keys = ["input"]
    for i in range(1, len(layers_list) - 1):
        keys.append(f"layer_{i}")
    keys.append("output")
    return {k: v for k, v in zip(keys, layers_list)}


# def load_default_data(base_path):
#     # replicate notebook defaults
#     p2 = base_path + "/2to4/cm13.0/tag_2.0to3.0_100000_0.1/DR2/CoM/input.csv"
#     p3 = base_path + "/2to4/cm13.0/tag_2.0to3.0_100000_0.1/DR3/CoM/input.csv"
#     data_2d = np.loadtxt(p2, delimiter=",", skiprows=1)
#     data_3d = np.loadtxt(p3, delimiter=",", skiprows=1)
#     data = np.vstack([data_2d, data_3d])
#     return data

def load_default_data(base_path, name="10_events", type="TRUTH3"):
    # replicate notebook defaults
    data_base = base_path + f"{type}/{name}.csv"
    data = np.loadtxt(data_base, delimiter=",", skiprows=1) 
    return data


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config-file", help="Path to JSON config file")
    parser.add_argument("--config-json", help="Config as JSON string")
    parser.add_argument(
        "--config-index",
        type=int,
        help="Index (0-based) into a JSON list or JSONL file. If omitted, $SLURM_ARRAY_TASK_ID-1 is used when set.",
    )
    parser.add_argument("--output-dir", default="results", help="Directory to write results")
    parser.add_argument("--name", default="10_events", help="Number of events to use")
    parser.add_argument("--type", default="LHEF", help="Type of data to use")
    args = parser.parse_args()

    if args.config_file is None and args.config_json is None:
        parser.error("Either --config-file or --config-json must be provided")

    if args.config_file:
        # Read file; support single JSON, JSON list, or JSONL (one JSON per line)
        with open(args.config_file, "r") as fh:
            content = fh.read()

        # Try to parse the whole content as JSON first
        try:
            parsed = json.loads(content)
        except json.JSONDecodeError:
            # Fallback to JSONL (one JSON object per non-empty line)
            lines = [l for l in content.splitlines() if l.strip()]
            if not lines:
                parser.error("Config file is empty or invalid JSON/JSONL")
            # determine index from arg or SLURM
            if args.config_index is None and "SLURM_ARRAY_TASK_ID" in os.environ:
                idx = int(os.environ["SLURM_ARRAY_TASK_ID"]) - 1
            else:
                idx = args.config_index
            if idx is None:
                parser.error("JSONL file provided but no --config-index or SLURM_ARRAY_TASK_ID set")
            if idx < 0 or idx >= len(lines):
                parser.error("--config-index out of range for JSONL file")
            cfg = json.loads(lines[idx])
        else:
            # parsed successfully; if it's a list, pick index
            if isinstance(parsed, list):
                if args.config_index is None and "SLURM_ARRAY_TASK_ID" in os.environ:
                    idx = int(os.environ["SLURM_ARRAY_TASK_ID"]) - 1
                else:
                    idx = args.config_index
                if idx is None:
                    parser.error("Config file contains a list; provide --config-index or set SLURM_ARRAY_TASK_ID")
                if idx < 0 or idx >= len(parsed):
                    parser.error("--config-index out of range for config list")
                cfg = parsed[idx]
            else:
                cfg = parsed
    else:
        cfg = json.loads(args.config_json)

    # defaults
    base_path = cfg.get("base_path", "/hepusers2/fuscomus/PlaNarNet/Data/")
    learning_rate = cfg.get("learning_rate", 0.1)
    epochs = int(cfg.get("epochs", 100))
    train_frac = float(cfg.get("train_frac", 0.7))
    val_frac = float(cfg.get("val_frac", 0.15))
    shuffle = bool(cfg.get("shuffle", True))
    random_seed = cfg.get("random_seed", None)
    threshold = float(cfg.get("threshold", 0.5))
    batch_size = cfg.get("batch_size", 1024)
    val_interval = cfg.get("val_interval", 5)

    data = load_default_data(base_path, name=args.name, type=args.type)
    use_weights = cfg.get("use_weights", False)

    # === Data Splitting ===
    if use_weights:
        # last column = weights, second-to-last = labels
        X = data[:, :-2]
        y = data[:, -2:-1]
        w = data[:, -1:]
    else:
        # no weights → drop the weight column, but keep X and y boundaries identical!
        X = data[:, :-2]
        y = data[:, -2:-1]
        w = np.ones((len(data), 1), dtype=np.float32)

    X_tensor = torch.tensor(X, dtype=torch.float32)
    y_tensor = torch.tensor(y, dtype=torch.float32)
    w_tensor = torch.tensor(w, dtype=torch.float32)

    # Build structure
    if "mlp_structure" in cfg:
        structure = cfg["mlp_structure"]
    elif "layers" in cfg:
        structure = build_structure_from_layers(cfg["layers"])
    else:
        print("Error: Config must include either 'mlp_structure' or 'layers'")
        exit(1)

    # instantiate model
    model = PlanarSphericalNN(
        structure=structure,
        criterion=nn.BCEWithLogitsLoss(reduction="none"),
        optimizer_class=optim.Adam,
        learn_rate=learning_rate,
        X_tensor=X_tensor,
        y_tensor=y_tensor,
        w_tensor=w_tensor,
        epochs=epochs,
        train_frac=train_frac,
        val_frac=val_frac,
        shuffle=shuffle,
        random_seed=random_seed,
        threshold=threshold,        
        batch_size=batch_size,
        val_interval=val_interval
    )

    # Training and validation step
    start_time = time.time()
    train_and_val = model.train_and_validate()
    end_time = time.time()
    elapsed_time = end_time - start_time
    elapsed_hms = str(timedelta(seconds=int(elapsed_time)))

    # Determine HL folder name (number of hidden layers)
    if "layers" in cfg:
        hidden_count = max(0, len(cfg["layers"]) - 2)
    else:
        # structure is a dict; count keys excluding input/output
        hidden_count = max(0, len([k for k in structure.keys() if k not in ("input", "output")] ))

    hl_folder = cfg.get("hl_folder", f"HL{hidden_count}")
    dest_dir = os.path.join(args.output_dir, hl_folder)
    os.makedirs(dest_dir, exist_ok=True)


    # create per-net subfolder and set up plot/result paths
    # append a unique suffix when running under SLURM array or when a config-index was provided
    job_suffix = ""
    if "SLURM_ARRAY_TASK_ID" in os.environ:
        job_suffix = f"_{os.environ['SLURM_ARRAY_TASK_ID']}"
    elif args.config_index is not None:
        job_suffix = f"_{args.config_index}"

    net_dir = os.path.join(dest_dir, f"net_{job_suffix}")
    os.makedirs(net_dir, exist_ok=True)

    # === PLOTS ===
    # File paths for plots (saved to net-specific folder)
    loss_file = os.path.join(net_dir, f"loss_{job_suffix}.png")
    acc_file = os.path.join(net_dir, f"acc_{job_suffix}.png")
    counter_file = os.path.join(net_dir, f"counter_{job_suffix}.png")
    probs_file_log = os.path.join(net_dir, f"probs_log_{job_suffix}.png")
    probs_file_lin = os.path.join(net_dir, f"probs_lin_{job_suffix}.png")
    confusion_file = os.path.join(net_dir, f"confusion_{job_suffix}.png")

    best_epoch = train_and_val["validation"]["best_epoch"]

    # --- Loss ---
    train_losses = train_and_val["training"]["train_losses"]
    val_losses = train_and_val["validation"]["val_losses"]
    plt.plot(train_losses, label="Train Loss")
    plt.plot(val_losses, label="Val Loss")
    plt.axvline(best_epoch, linestyle="--", label="Best Epoch")
    plt.legend()
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.savefig(loss_file)
    plt.close()

    # --- Accuracy ---
    train_accs = train_and_val["training"]["train_accs"]
    val_accs = train_and_val["validation"]["val_accs"]
    plt.plot(train_accs, label="Train Acc")
    plt.plot(val_accs, label="Val Acc")
    plt.axvline(best_epoch, linestyle="--", label="Best Epoch")
    plt.legend()
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.savefig(acc_file)
    plt.close()

    # --- Counter ---
    counter_store = train_and_val["validation"]["counter"]
    plt.plot(counter_store, label="Early Stop Counter")
    plt.axhline(50, linestyle="--", label="Patience")  # if patience=50
    plt.legend()
    plt.xlabel("Epoch")
    plt.ylabel("Counter")
    plt.savefig(counter_file)
    plt.close()

    # --- Validation Probabilities ---
    # --- log ---
    validation_probs_log = train_and_val["validation"]["val_probs"]
    val_labels = train_and_val["validation"]["val_labels"]

    probs0 = validation_probs_log[val_labels==0].cpu()
    probs1 = validation_probs_log[val_labels==1].cpu()

    weights0 = torch.ones_like(probs0) / len(probs0)
    weights1 = torch.ones_like(probs1) / len(probs1)

    plt.hist(probs0, weights=weights0, alpha=0.5, label="class 0")
    plt.hist(probs1, weights=weights1, alpha=0.5, label="class 1")
    plt.yscale("log")
    plt.legend()
    plt.xlabel("Predicted Probability")
    plt.ylabel("Fraction of Events")
    plt.ylim(top=1)
    # plt.title("Validation Probabilities")
    plt.savefig(probs_file_log)
    plt.close()

    # --- lin ---
    validation_probs_lin = train_and_val["validation"]["val_probs"]
    val_labels = train_and_val["validation"]["val_labels"]

    probs0 = validation_probs_lin[val_labels==0].cpu()
    probs1 = validation_probs_lin[val_labels==1].cpu()

    weights0 = torch.ones_like(probs0) / len(probs0)
    weights1 = torch.ones_like(probs1) / len(probs1)
    
    plt.hist(probs0, weights=weights0, alpha=0.5, label="class 0")
    plt.hist(probs1, weights=weights1, alpha=0.5, label="class 1")
    plt.legend()
    plt.xlabel("Predicted Probability")
    plt.ylabel("Fraction of Events")
    plt.ylim(0, 1.0)
    # plt.title("Validation Probabilities")
    plt.savefig(probs_file_lin)
    plt.close()

    # --- Confusion Matrix ---
    confusion_matrix = train_and_val["final"]["confusion_matrix"]

    # Nomrlaize row wise
    cm_normalized = confusion_matrix.astype(float) / confusion_matrix.sum(axis=1, keepdims=True)

    plt.figure()
    sns.heatmap(cm_normalized, annot=True, fmt=".2f")
    plt.savefig(confusion_file)
    plt.close()


    # === Save config copy and results JSON ===
    cfg_copy_file = os.path.join(net_dir, f"net_{job_suffix}.json")
    with open(cfg_copy_file, "w") as fh:
        json.dump(cfg, fh, indent=2)

    out = {
        "best_epoch": train_and_val["validation"]["best_epoch"], 
        "best_val_loss": float(f'{train_and_val["validation"]["best_val_loss"]:.3f}'),
        "best_val_acc": float(f'{train_and_val["validation"]["best_val_acc"]:.3f}'),
        "best_train_acc": float(f'{train_and_val["training"]["train_acc"]:.3f}'),
        "auc": float(f'{train_and_val["final"]["auc"]:.3f}'),
        "runtime": elapsed_hms,   
        "runtime_seconds": float(f"{elapsed_time:.3f}"),
        "loss_plot": loss_file,
        "acc_plot": acc_file,
        "counter_plot": counter_file,
        "probs_plot_log": probs_file_log,
        "probs_plot_lin": probs_file_lin,
        "confusion_plot": confusion_file
    }

    outfile = os.path.join(net_dir, f"result_{job_suffix}.json")
    with open(outfile, "w") as fh:
        json.dump(out, fh, indent=2)

    print("Wrote results to", outfile)

if __name__ == "__main__":
    main()
