#!/usr/bin/env python3

import os
import csv
from typing import List, Dict

# Usage: python3 lhe_to_csv.py

# The DRToM does not output .events anymore, just .tar.gz's so this would need to change to read those
# but I am lazy so am pulling from old .events in the Hadronization area

INPUT_BASE = "/raid/adisk06/users/fuscomus/Hadronization/LHEF/TeV13p0_22000"
OUTPUT_BASE = "/hepusers2/fuscomus/PlaNarNet/Data/LHEF"


def parse_event_particles(lines_iter):
    """
    Parse one <event> block from an LHE/.events file.
    """
    header = None
    particles = []

    for raw in lines_iter:

        if "<event>" in raw:
            header = None
            particles = []
            continue

        if "</event>" in raw:
            if header is None:
                return None, None
            return header, particles

        if header is None:
            if raw.strip() == "":
                continue
            header = raw.strip()

        else:
            if raw.strip() == "":
                continue
            particles.append(raw.strip())

    return None, None


def parse_particle_line(cols: List[str]) -> Dict:

    def safe_float(i):
        try:
            return float(cols[i])
        except Exception:
            return None

    out = {}

    out["px"] = safe_float(6)
    out["py"] = safe_float(7)
    out["pz"] = safe_float(8)
    out["E"] = safe_float(9)

    return out


def extract_outgoing_particles(header: str, particle_lines: List[str]):

    tokens = header.split()

    try:
        nup = int(tokens[0])
    except Exception:
        nup = len(particle_lines)

    particles = []

    for i in range(min(nup, len(particle_lines))):
        cols = particle_lines[i].split()
        particles.append(parse_particle_line(cols))

    # First two incoming, next four outgoing
    if len(particles) >= 6:
        outgoing = particles[2:6]
    else:
        outgoing = particles[2:]

    return outgoing[:4]


def convert_particle_to_features(p):

    px = p.get("px")
    py = p.get("py")
    pz = p.get("pz")
    E  = p.get("E")

    if E is None or E == 0:
        return ["", "", ""]

    return [
        px / E if px is not None else "",
        py / E if py is not None else "",
        pz / E if pz is not None else ""
    ]


def write_event(writer, outgoing, label):

    row = []

    for p in outgoing:
        row += convert_particle_to_features(p)

    # Pad to 4 particles
    while len(row) < 12:
        row.append("")

    row.append(label)

    writer.writerow(row)


def process_events_file(filepath, writer, label, max_events, counter):

    with open(filepath, "r") as fh:

        while counter[label] < max_events:

            header, particle_lines = parse_event_particles(fh)

            if header is None:
                break

            outgoing = extract_outgoing_particles(header, particle_lines)

            write_event(writer, outgoing, label)

            counter[label] += 1

            if counter[label] % 1000 == 0:
                print(f"{label} : {counter[label]} events")


def main():

    n_events = int(input("How many 2D and 3D events do you want? "))

    output_file = os.path.join(
        OUTPUT_BASE,
        f"{n_events}_events.csv"
    )

    os.makedirs(OUTPUT_BASE, exist_ok=True)

    counter = {
        "1": 0,  # 2D
        "0": 0   # 3D
    }

    with open(output_file, "w", newline="") as outf:

        writer = csv.writer(outf)

        header = []

        for i in range(1, 5):
            header += [f"px{i}", f"py{i}", f"pz{i}"]

        header.append("label")

        writer.writerow(header)

        # Walk through all folders
        for dirpath, dirnames, filenames in os.walk(INPUT_BASE):

            folder = os.path.basename(dirpath)

            # Only use O4 folders
            if "_O4_" not in folder:
                continue

            # Determine label
            if "_2D_" in folder:
                label = "1"

            elif "_3D_" in folder:
                label = "0"

            else:
                continue

            # Skip if already enough
            if counter[label] >= n_events:
                continue

            event_files = sorted([
                f for f in filenames
                if f.endswith(".events")
            ])

            for fname in event_files:

                if counter[label] >= n_events:
                    break

                fpath = os.path.join(dirpath, fname)

                print(f"Processing {fpath}")

                process_events_file(
                    filepath=fpath,
                    writer=writer,
                    label=label,
                    max_events=n_events,
                    counter=counter
                )

            # Stop completely if both done
            if (
                counter["1"] >= n_events and
                counter["0"] >= n_events
            ):
                break

    print()
    print("Finished.")
    print(f"2D events : {counter['1']}")
    print(f"3D events : {counter['0']}")
    print(f"Output     : {output_file}")


if __name__ == "__main__":
    main()