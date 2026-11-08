"""May this foot have an edge bias b?  The plausibility verdicts of the registrations of one foot over all its photo groups, as one decision (v2, decision thread 2026-10-19) -> foot_b_decision.json.

`scripts/s1_from_sheet.py` registers the scans of a foot to the photo world once per photo group (cameras, B4 hull, chain mesh of that group) and checks every registration against the foot the photos of that group saw.
A registration that is placed right for one group and wrong for another is not placed right: the foot in the scan did not stand where the photos of every group saw it.  The verdict is therefore taken per foot:

    * b exists only where at least one group was checked against the B4 hull and passed, and none failed;
    * a failure in any group (against the hull, or against the chain mesh where that is the reference) is no b for the whole foot;
    * a group that could only be checked against the chain mesh (hull not reliable; 20 mm and 30 degrees, kept only as the record that the check could be made) cannot release b alone;
    * a group whose check could not be made or whose scan was not registered counts like a failure.

    python scripts/b_foot_decision.py --registration 1=<out1>/P01_L_registration.json --registration 2=<out2>/P01_L_registration.json ... [--scans blue2.obj ...] --out foot_b_decision.json

Each `--registration` is `<group name>=<path>` of the `<subject>_<side>_registration.json` that `s1_from_sheet.py` wrote for that group; `--scans` (file names as in the registration files) restricts the decision to the scans that b is
measured against (default: every scan in the files).  `scripts/make_edge_bias_file.py --foot-decision foot_b_decision.json` refuses to write a sheet-registered b where `b_allowed` is false.  Nothing here reads a size.
For a sealed subject (P03) give `--out` inside `sealed_phase2/`.
"""
import argparse
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from measurement import sheet_registration as shr  # noqa: E402


def entries_of(group, path, scans=None):
    """One entry per scan row of a `<subject>_<side>_registration.json` (all of them, or those named in `scans`): dict(group, scan, plausibility, registered)."""
    rec = json.load(open(path, encoding='utf-8'))
    rows = rec.get('scans')
    if rows is None:
        raise SystemExit(f'{path} is not a registration file of scripts/s1_from_sheet.py (no "scans")')
    names = None if scans is None else set(scans)
    out = []
    for row in rows:
        if names is not None and row.get('file') not in names:
            continue
        reg = row.get('registration')
        out.append(dict(group=group, scan=row.get('file'), plausibility=None if reg is None else reg.get('plausibility'), registered=bool(reg and (reg.get('ok') or reg.get('plausibility') is not None))))
    if names is not None:
        missing = names - {e['scan'] for e in out}
        if missing:
            raise SystemExit(f'{path}: no scan named {sorted(missing)} (it has {[r.get("file") for r in rows]})')
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--registration', action='append', required=True, metavar='GROUP=PATH', help='the registration file of one photo group (repeatable, one per group of the foot)')
    ap.add_argument('--scans', nargs='+', default=None, help='file names of the scans that b is measured against (default: all scans in the files)')
    ap.add_argument('--out', required=True)
    a = ap.parse_args(argv)
    entries = []
    for item in a.registration:
        if '=' not in item:
            raise SystemExit(f'--registration {item!r}: give GROUP=PATH')
        group, path = item.split('=', 1)
        entries += entries_of(group, path, a.scans)
    res = shr.foot_plausibility(entries)
    res['groups'] = sorted({e['group'] for e in entries})
    res['scans'] = None if a.scans is None else list(a.scans)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, 'w', encoding='utf-8') as fh:
        json.dump(res, fh, indent=1, ensure_ascii=False, default=float)
    print(('b allowed' if res['b_allowed'] else 'NO b for this foot: ' + '; '.join(res['reasons'])) + f"  ({res['counts']})  -> {a.out}")
    return res


if __name__ == '__main__':
    main()
