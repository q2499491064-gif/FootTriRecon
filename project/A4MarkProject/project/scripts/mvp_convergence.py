"""Last outer round of every MVP fit, from the logged solver history of the packaged results (CPU, reads ``groups/<name>/fit_mvp.json`` only).

Per group: converged flag, number of outer rounds, change of the exact FL / FW between the last two rounds, relative change of f_shape in the last round, constraint
violation at the last round (negative = inside the interval, distance to the nearer bound), round returned.

    python scripts/mvp_convergence.py --results <data>/derived/c5/mvp/tight --output <data>/derived/c5/mvp/tight/convergence.md
"""
import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--results', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--threshold', type=float, default=0.2, help='mm; last-round change above this counts as not settled')
    args = parser.parse_args()
    lines = ['# Last outer round of the MVP fits (from the solver history)', '',
             '| group | converged | rounds | last-round change FL | last-round change FW | f_shape rel. change | violation FL | violation FW | returned round | changes above threshold |',
             '|---|:---:|---:|---:|---:|---:|---:|---:|---:|:---:|']
    unsettled = settled = 0
    rows = []
    for folder in sorted((args.results / 'groups').iterdir()):
        fit = json.loads((folder / 'fit_mvp.json').read_text(encoding='utf-8'))
        solver = fit['solver']
        history = solver['history']
        last = history[-1]
        before = history[-2] if len(history) > 1 else None                     # one round only: no constraint, nothing to settle
        dfl, dfw = (float('nan'),) * 2 if before is None else (last['exact'][k] - before['exact'][k] for k in ('FL', 'FW'))
        above = before is not None and max(abs(dfl), abs(dfw)) > args.threshold
        unsettled += above
        settled += not above
        rows.append((folder.name, solver['converged'], len(history), dfl, dfw, last['f_shape_relative_change'], (last.get('violation') or {}).get('FL', float('nan')), (last.get('violation') or {}).get('FW', float('nan')), solver['returned_round'], above))
    for name, converged, rounds, dfl, dfw, rel, vfl, vfw, returned, above in rows:
        lines.append(f"| {name} | {'yes' if converged else 'no'} | {rounds} | {dfl:+.2f} | {dfw:+.2f} | {rel if rel is not None else float('nan'):.4f} | {vfl:+.2f} | {vfw:+.2f} | {returned} | {'yes' if above else ''} |")
    lines += ['', f'Groups with a last-round change of FL or FW above {args.threshold} mm: {unsettled} of {len(rows)}.',
              '', 'Violation is the signed distance of the exact size to the nearer interval bound (negative = inside, the constraint holds); `returned round` is the feasible round with the smallest f_shape.']
    args.output.write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
