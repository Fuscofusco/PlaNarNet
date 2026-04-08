#!/usr/bin/env python3

# Simple LHE parser to print the four outgoing particles for a chosen event.
# Single file usage: python get_NN_data.py "path\to\file.lhe" "TrainingData\my_out.csv"
# Directory usage: python get_NN_data.py "LHEF\DRToM\2to4\cm13.0\tag_2.0to3.0_1000_0.1"

import sys
import argparse
from typing import List, Dict
import csv
import os


def parse_event_particles(lines_iter):
    """
    Stream until header and particle lines for one event are captured.
    Returns (nup, particles_lines) or (None, None) at EOF.
    """
    header = None
    particles: List[str] = []
    for raw in lines_iter:
        if '<event>' in raw:
            # start collecting
            header = None
            particles = []
            continue
        if '</event>' in raw:
            if header is None:
                return None, None
            return header, particles
        if header is None:
            if raw.strip() == '':
                continue
            header = raw.strip()
        else:
            if raw.strip() == '':
                continue
            particles.append(raw.strip())
    return None, None


def parse_particle_line(cols: List[str]) -> Dict:
    # LHE particle line columns (common): id, status, m1, m2, col1, col2, px, py, pz, E, m, ...
    out = {}
    try:
        out['id'] = int(cols[0])
    except Exception:
        out['id'] = cols[0]
    try:
        out['status'] = int(cols[1])
    except Exception:
        out['status'] = cols[1]
    try:
        out['mother1'] = int(cols[2])
        out['mother2'] = int(cols[3])
    except Exception:
        out['mother1'] = cols[2] if len(cols) > 2 else None
        out['mother2'] = cols[3] if len(cols) > 3 else None
    # kinematics
    def safe_float(i):
        try:
            return float(cols[i])
        except Exception:
            return None
    out['px'] = safe_float(6)
    out['py'] = safe_float(7)
    out['pz'] = safe_float(8)
    out['E'] = safe_float(9)
    out['m'] = safe_float(10)
    out['raw'] = ' '.join(cols)
    return out


def format_outgoing_from_event(header: str, particle_lines: List[str]) -> List[str]:
    # Return a list of formatted lines for this event (no printing).
    tokens = header.split()
    try:
        nup = int(tokens[0])
    except Exception:
        nup = len(particle_lines)

    particles = []
    for i in range(min(nup, len(particle_lines))):
        cols = particle_lines[i].split()
        particles.append(parse_particle_line(cols))

    # Assumption from user: first two are incoming, next four are outgoing
    if len(particles) >= 6:
        outgoing = particles[2:6]
    else:
        outgoing = [p for idx, p in enumerate(particles) if idx >= 2 and (isinstance(p.get('status'), int) and p.get('status') > 0)]

    lines: List[str] = []
    if not outgoing:
        lines.append(f"Event nup={nup}: No outgoing particles found using heuristics.")
        return lines

    lines.append(f"Event nup={nup}, outgoing_count={len(outgoing)}")
    for i, p in enumerate(outgoing[:4], start=1):
        lines.append(
            f"Outgoing #{i} : id={p.get('id')} px={p.get('px')} py={p.get('py')} pz={p.get('pz')} E={p.get('E')} m={p.get('m')}")
        lines.append(f"  raw: {p.get('raw')}")
    lines.append("")
    return lines


def extract_outgoing_particles(header: str, particle_lines: List[str]) -> List[Dict]:
    """Return a list of up to 4 outgoing particle dicts (px,py,pz,E,m,id,raw).
    Uses the same heuristic as the human-readable formatter.
    """
    tokens = header.split()
    try:
        nup = int(tokens[0])
    except Exception:
        nup = len(particle_lines)

    particles = []
    for i in range(min(nup, len(particle_lines))):
        cols = particle_lines[i].split()
        particles.append(parse_particle_line(cols))

    # Assumption from user: first two are incoming, next four are outgoing
    if len(particles) >= 6:
        outgoing = particles[2:6]
    else:
        outgoing = [p for idx, p in enumerate(particles) if idx >= 2 and (isinstance(p.get('status'), int) and p.get('status') > 0)]

    # ensure at most 4
    return outgoing[:4]


def main():
    parser = argparse.ArgumentParser(description='Extract up to 4 outgoing particle kinematics from an LHE file and always write CSV.')
    parser.add_argument('input', help='Path to input LHE file')
    parser.add_argument('output', nargs='?', default=None, help='(Optional) Output CSV file or output directory when input is directory')
    args = parser.parse_args()

    path = args.input
    out_arg = args.output

    def write_row_for_outgoing(writer, outgoing, label='1'):
        row = []
        for p in outgoing:
            px = p.get('px')
            py = p.get('py')
            pz = p.get('pz')
            E = p.get('E')
            if E not in (None, 0):
                row += [px / E if px is not None else '',
                        py / E if py is not None else '',
                        pz / E if pz is not None else '']
            else:
                row += ['' if px is None else '',
                        '' if py is None else '',
                        '' if pz is None else '']
        while len(row) < 12:
            row.append('')

        # Label for if event is planar or not (provided)
        row.append(str(label))
        
        writer.writerow(row)

    def process_lhe_file_to_writer(fpath, writer, label='1'):
        nonlocal current, written_events
        try:
            with open(fpath, 'r') as fh:
                while True:
                    header, particle_lines = parse_event_particles(fh)
                    if header is None:
                        break
                    current += 1
                    outgoing = extract_outgoing_particles(header, particle_lines)
                    write_row_for_outgoing(writer, outgoing, label)
                    written_events += 1
        except FileNotFoundError:
            print(f"Input file not found while processing: {fpath}")

    current = 0
    written_events = 0

    try:
        if os.path.isdir(path):
            base_in = os.path.abspath(path)
            # Walk tree; process any folder named 'CoM' or 'lab'
            for dirpath, dirnames, filenames in os.walk(base_in):
                bname = os.path.basename(dirpath)
                if bname not in ('CoM', 'lab'):
                    continue
                lhe_files = sorted([f for f in filenames if f.lower().endswith('.lhe')])
                if not lhe_files:
                    continue

                # Build relative path to preserve structure under TrainingData.
                parts = os.path.abspath(dirpath).split(os.sep)
                rel_parts = None
                if 'LHEF' in parts:
                    idx = parts.index('LHEF')
                    rel_parts = parts[idx+1:]
                else:
                    rel_parts = os.path.relpath(dirpath, start=base_in).split(os.sep)

                # Determine DR label from parent directory name (DR2->1, DR3->0)
                parent = os.path.basename(os.path.dirname(dirpath))
                if parent == 'DR2':
                    folder_label = '1'
                elif parent == 'DR3':
                    folder_label = '0'
                else:
                    folder_label = '2' # Make it obvious that there is an issue 

                outdir = os.path.join('TrainingData', *rel_parts)
                os.makedirs(outdir, exist_ok=True)
                outcsv = os.path.join(outdir, 'input.csv')
                with open(outcsv, 'w', newline='') as outf:
                    writer = csv.writer(outf)
                    header_row = []
                    for i in range(1, 5):
                        header_row += [f'px{i}', f'py{i}', f'pz{i}']
                    header_row.append('label')
                    writer.writerow(header_row)
                    for fname in lhe_files:
                        fpath = os.path.join(dirpath, fname)
                        process_lhe_file_to_writer(fpath, writer, label=folder_label)
                print(f"Wrote {written_events} events to {outcsv}")
        else:
            # Single file mode
            outpath = out_arg if out_arg is not None else os.path.join('TrainingData', 'outgoing_particles.csv')
            os.makedirs(os.path.dirname(outpath), exist_ok=True)
            # Determine label for single-file mode from path parts
            parts = os.path.abspath(path).split(os.sep)
            if 'DR2' in parts:
                single_label = '1'
            elif 'DR3' in parts:
                single_label = '0'
            else:
                single_label = '2' # Make it obvious that there is an issue

            with open(path, 'r') as fh, open(outpath, 'w', newline='') as outf:
                writer = csv.writer(outf)
                header_row = []
                for i in range(1, 5):
                    header_row += [f'px{i}', f'py{i}', f'pz{i}']
                header_row.append('label')
                writer.writerow(header_row)
                while True:
                    header, particle_lines = parse_event_particles(fh)
                    if header is None:
                        break
                    current += 1
                    outgoing = extract_outgoing_particles(header, particle_lines)
                    write_row_for_outgoing(writer, outgoing, single_label)
                    written_events += 1
            print(f"Wrote {written_events} events to {outpath}")
    except FileNotFoundError:
        print(f"Input file or directory not found: {path}")
        sys.exit(2)
    except Exception as e:
        print(f"Error while processing: {e}")
        sys.exit(3)


if __name__ == '__main__':
    main()
