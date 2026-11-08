"""The B4 file of the pinned tier (v2 item 4, kappa_pin): the same MVP-format file with the task tolerance `tau` of FL and FW set to the pin half width (default 0.25 mm), nothing else changed.

    python scripts/mvp_b4_pin_file.py --in <data>/derived/b4_mvp/mvp_direct_measurements_v2.json --out <work>/mvp_direct_measurements_v2_pin.json [--pin 0.25]

`parse_b4` (`reconstruction/mvp/b4_io.py`, frozen) takes `kappa = min(tau, k sigma_nonshared)` per size.  With `tau` = the pin and the geometric interval mode, `half_width = max(kappa, min_half_width)`; running the fits with
`--interval-mode geo --min-half-width <pin>` gives the half width exactly `pin` for every size with a point estimate (kappa never exceeds the pin, the minimum half width lifts a smaller one to it).  Sizes with bounds
only, cases without B4 and the hull bounds are not touched, so the pinned tier differs from the recommended one in the width of the point intervals and nothing else:

    recommended   --interval-mode geo --kappa-source with_model --min-half-width 0.75           (half width max(min(tau, sigma_with_model), 0.75))
    pin           --interval-mode geo --kappa-source with_model --min-half-width 0.25  + this file  (half width 0.25)

The original `tau` stays in each size as `tau_unpinned`, the header gets `kappa_pin_mm`; `--check` reads a file and says whether every point-estimate size carries the pin.
"""
import argparse
import json

SIZES = ('FL', 'FW')
PIN_MM = 0.25


def pin_file(data, pin=PIN_MM):
    """-> (new dict, number of sizes pinned).  `data` is the loaded MVP file; it is not changed."""
    out = json.loads(json.dumps(data))
    n = 0
    for case in out['cases'].values():
        for q in SIZES:
            e = case.get(q)
            if not e:                                           # no B4 for this size (axis check, unavailable): nothing to pin
                continue
            e.setdefault('tau_unpinned', e.get('tau'))
            e['tau'] = float(pin)
            n += 1
    out['kappa_pin_mm'] = float(pin)
    return out, n


def check(data):
    """-> (n sizes, list of 'case/size' whose tau is not the pin).  A file without `kappa_pin_mm` is not a pinned file."""
    pin = data.get('kappa_pin_mm')
    bad = [] if pin is not None else ['(no kappa_pin_mm in the header)']
    n = 0
    for key, case in data['cases'].items():
        for q in SIZES:
            e = case.get(q)
            if e:
                n += 1
                if pin is not None and abs(float(e['tau']) - pin) > 1e-12:
                    bad.append(f'{key}/{q}')
    return n, bad


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--in', dest='src', required=True)
    ap.add_argument('--out')
    ap.add_argument('--pin', type=float, default=PIN_MM)
    ap.add_argument('--check', action='store_true', help='only read --in and report whether it is a pinned file')
    a = ap.parse_args()
    data = json.load(open(a.src))
    if a.check:
        n, bad = check(data)
        print(f'{n} sizes, not pinned: {bad or "none"}')
        raise SystemExit(1 if bad else 0)
    if not a.out:
        ap.error('--out is required')
    out, n = pin_file(data, a.pin)
    json.dump(out, open(a.out, 'w'), indent=1)
    print(f'{n} sizes of {len(out["cases"])} cases pinned to tau = {a.pin} mm -> {a.out}')


if __name__ == '__main__':
    main()
