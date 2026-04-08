#!/usr/bin/env python3
"""Summarize result__*.json files into a LaTeX table.

Usage examples:
  python summarize_results.py --results-dir . --hl HL2 --out summary_HL2.tex
  python summarize_results.py --results-dir . --all --out summary_all.tex
"""
from pathlib import Path
import json
import argparse
import textwrap


def find_config_hidden(net_dir: Path):
    # Try common config filenames for hidden layer sizes
    # First look for any explicit common config names
    for name in ("config.json", "model_config.json", "params.json", "arch.json"):
        p = net_dir / name
        if p.exists():
            try:
                j = json.loads(p.read_text())
                for k in ("hidden_layers", "hidden_layer_sizes", "layers", "architecture"):
                    if k in j:
                        val = j[k]
                        if k == "layers" and isinstance(val, list):
                            return val[1:-1] if len(val) > 2 else []
                        return val
            except Exception:
                pass
    # Also inspect any other JSON files in the net dir (e.g., net__1.json)
    for p in sorted(net_dir.glob("*.json")):
        if p.name.startswith("result__"):
            continue
        try:
            j = json.loads(p.read_text())
        except Exception:
            continue
        for k in ("hidden_layers", "hidden_layer_sizes", "layers", "architecture", "layers"):
            if k in j:
                val = j[k]
                if k == "layers" and isinstance(val, list):
                    return val[1:-1] if len(val) > 2 else []
                return val
    return None


def extract_from_result(j: dict):
    bvl = j.get("best_val_loss")
    va = j.get("best_val_acc") or j.get("best_val_accuracy")
    ta = j.get("best_train_acc") or j.get("best_train_accuracy")
    auc = j.get("auc")
    runtime_s = j.get("runtime_seconds")
    if runtime_s is None:
        # try parsing runtime string (e.g., "4 days, 2:35:13") -> best-effort skip
        runtime_s = j.get("runtime")
    return bvl, va, ta, auc, runtime_s


def gather(results_dir: Path, hl_filter: str = None):
    rows = []
    for hl in sorted(results_dir.glob("HL*")):
        if not hl.is_dir():
            continue
        if hl_filter and hl.name != hl_filter:
            continue
        for net in sorted(hl.glob("net__*")):
            if not net.is_dir():
                continue
            # find all result__*.json files
            for rf in sorted(net.glob("result__*.json")):
                try:
                    j = json.loads(rf.read_text())
                except Exception:
                    continue
                hidden = None
                # 1) check result JSON for explicit architecture
                for key in ("hidden_layers", "hidden_layer_sizes", "architecture", "layers"):
                    if key in j:
                        val = j[key]
                        if key == "layers" and isinstance(val, list):
                            hidden = val[1:-1] if len(val) > 2 else []
                        else:
                            hidden = val
                        break
                # 2) try config files
                if hidden is None:
                    hidden = find_config_hidden(net)
                # 3) fallback label to net folder
                if hidden is None:
                    hidden = f"{hl.name}/{net.name}"

                bvl, va, ta, auc, runtime_s = extract_from_result(j)
                rows.append({
                    "hl": hl.name,
                    "net": net.name,
                    "hidden": hidden,
                    "bvl": bvl,
                    "va": va,
                    "ta": ta,
                    "auc": auc,
                    "runtime": runtime_s,
                    "path": str(rf.relative_to(results_dir))
                })
    return rows


def format_hidden(h):
    # Pretty-print hidden layer specification
    if isinstance(h, (list, tuple)):
        return ", ".join(str(x) for x in h)
    # If it's a string like "[32, 32]", strip surrounding brackets
    if isinstance(h, str) and h.startswith("[") and h.endswith("]"):
        return h[1:-1].strip()
    return str(h)


def make_latex_table(rows, caption=None, label="tab:summary"):
    if not rows:
        return "% No rows found"
    lines = []
    lines.append("\\begin{table}[h]")
    lines.append("    \\centering")
    if caption:
        lines.append(f"    \\caption{{{caption}}}")
    lines.append("    \\begin{tabular}{|c|c|c|c|c|c|}")
    lines.append("    \\hline")
    lines.append("    Hidden layers & BVL & VA & TA & AUC & Runtime \\\\  ")
    lines.append("    \\hline")
    for r in rows:
        hidden = format_hidden(r["hidden"]) 
        bvl = f"{r['bvl']:.3f}" if isinstance(r['bvl'], (int, float)) else r['bvl']
        va = f"{r['va']:.3f}" if isinstance(r['va'], (int, float)) else r['va']
        ta = f"{r['ta']:.3f}" if isinstance(r['ta'], (int, float)) else r['ta']
        auc = f"{r['auc']:.3f}" if isinstance(r['auc'], (int, float)) else r['auc']
        runtime = int(r['runtime']) if isinstance(r['runtime'], (int, float)) else r['runtime']
        lines.append(f"    {hidden} & {bvl} & {va} & {ta} & {auc} & {runtime} \\\\    ")
    lines.append("    \\hline")
    lines.append("    \\end{tabular}")
    lines.append(f"    \\label{{{label}}}")
    lines.append("\\end{table}")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(description="Summarize result__*.json into a LaTeX table")
    ap.add_argument("--results-dir", default=Path(__file__).parent, type=Path,
                    help="Top-level results directory (contains HL* folders)")
    ap.add_argument("--hl", help="Specific HL folder to summarize (e.g., HL2)")
    ap.add_argument("--all", action="store_true", help="Include all HL folders")
    ap.add_argument("--out", help="Write LaTeX output to file (otherwise prints)")
    ap.add_argument("--caption", default=None, help="Table caption text")
    args = ap.parse_args()

    if not args.all and not args.hl:
        ap.error("must pass --hl HLn or --all")

    rows = gather(args.results_dir, hl_filter=args.hl if not args.all else None)
    # sort by hl then net
    rows = sorted(rows, key=lambda r: (r['hl'], r['net']))

    caption = args.caption
    if caption is None and args.hl:
        caption = f"Summary chart for MLP with {args.hl} (selected nets)."
    elif caption is None:
        caption = "Summary chart for MLP (all HLs)."

    table = make_latex_table(rows, caption=caption, label="tab:results_summary")

    if args.out:
        p = Path(args.out)
        p.write_text(table)
        print(f"Wrote LaTeX table to {p}")
    else:
        print(table)


if __name__ == "__main__":
    main()
