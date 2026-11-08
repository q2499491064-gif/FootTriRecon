"""The registration share of sigma_edge from the Foot3D sensitivity runs (`direct_measure.registration_term`): a report, nothing is added to the measured sigma_edge.

    python scripts/registration_term.py --sensitivity <dir with 1mm 2mm 3mm> [--out table.json] [--sd 0.9 1.2 ...] [--sigma-edge 0.90]

--sensitivity: the folder of the three runs of `edge_bias_registration_sensitivity.py` (`derived/c2_foot3d/edge_bias/registration_sensitivity/` of the data repository).  Writes the table (--out) and prints the term
for every registration SD given, the pure-translation reading first (the one of the report) and the envelope beside it; with --sigma-edge (the measured value) also the part of it that can be attributed to the
registration and its share of the variance.  Reads no scan, no photo, no size.
"""
import argparse
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from direct_measure import registration_term as rt  # noqa: E402


def load_runs(folder):
    return {x: json.load(open(os.path.join(folder, name, 'registration_sensitivity.json'))) for name, x in rt.LEVELS_MM.items()}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--sensitivity', required=True)
    ap.add_argument('--out')
    ap.add_argument('--sd', nargs='*', type=float, default=[])
    ap.add_argument('--sigma-edge', type=float)
    a = ap.parse_args(argv)
    table = rt.build_table(load_runs(a.sensitivity))
    if a.out:
        json.dump(table, open(a.out, 'w'), indent=1)
    print('levels (mm)        ', table['levels_mm'])
    print('translation only   ', [round(x, 2) for x in table['translation_only']])
    print('envelope           ', [round(x, 2) for x in table['envelope']])
    print('max change of b    ', [round(x, 2) for x in table['b_max_change_mm']])
    for sd in a.sd:
        for kind in ('translation_only', 'envelope'):
            r = rt.registration_share(a.sigma_edge, sd, table, kind) if a.sigma_edge is not None else rt.registration_term(sd, table, kind)
            print(f'SD {sd:g} mm  {kind:17s}', {k: (round(v, 2) if isinstance(v, float) else v) for k, v in r.items()})
    return table


if __name__ == '__main__':
    main()
