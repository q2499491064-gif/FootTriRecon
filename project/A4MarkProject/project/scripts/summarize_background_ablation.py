"""Summarize background ablation results without inventing missing metrics."""

# Migration: resolve bundled initialization weights independently of the old computer.
import os as _migration_os
from pathlib import Path as _MigrationPath
_migration_os.environ['TORCH_HOME'] = str(_MigrationPath(__file__).resolve().parents[1] / 'pretrained/torch')


from pathlib import Path
import argparse
import csv
import json


FIELDS = (
    "subject",
    "background_type",
    "foot_state",
    "non_metric_status",
    "line_source",
    "geometry_status",
    "line_rms_px",
    "scale_relative_std",
    "leave_one_view_out_max_relative_change",
    "contact_rms_mm",
    "max_penetration_mm",
    "accepted",
    "reasons",
)
METRICS = (
    "line_rms_px",
    "scale_relative_std",
    "leave_one_view_out_max_relative_change",
    "contact_rms_mm",
    "max_penetration_mm",
)


def _read_json(path):
    path = Path(path)
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None


def _empty_row(audit):
    row = {field: "" for field in FIELDS}
    row.update(
        subject=audit["subject"],
        background_type=audit["background_type"],
        foot_state=audit["foot_state"],
    )
    return row


def summarize(
    audit_csv,
    non_metric_root,
    automatic_root,
    manual_root,
    output,
):
    output = Path(output)
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite summary: {output}")
    with Path(audit_csv).open(encoding="utf-8-sig", newline="") as stream:
        audit_rows = list(csv.DictReader(stream))

    rows = []
    for audit in audit_rows:
        subject = audit["subject"]
        native_path = Path(non_metric_root) / f"{subject}_background_test" / "result.json"
        native = _read_json(native_path)
        if native is None:
            row = _empty_row(audit)
            row.update(non_metric_status="NOT_RUN", reasons='["RESULT_NOT_AVAILABLE"]')
            rows.append(row)
            continue
        native_status = native.get("status", "UNKNOWN")
        if native_status == "FAIL":
            row = _empty_row(audit)
            detail = ": ".join(
                value
                for value in (
                    native.get("failure_stage"),
                    native.get("failure_message"),
                )
                if value
            )
            row.update(
                non_metric_status="FAIL",
                reasons=json.dumps([detail] if detail else [], ensure_ascii=False),
            )
            rows.append(row)
            continue

        found = False
        for source, root in (("automatic", automatic_root), ("manual", manual_root)):
            result = _read_json(Path(root) / subject / "result.json")
            if result is None:
                continue
            found = True
            row = _empty_row(audit)
            reasons = result.get("reasons", [])
            geometry_status = (
                "FAIL" if "INSUFFICIENT_A4_GEOMETRY" in reasons else "PASS"
            )
            row.update(
                non_metric_status=native_status,
                line_source=source,
                geometry_status=geometry_status,
                accepted=result.get("SCALE_STATUS") == "AVAILABLE",
                reasons=json.dumps(reasons, ensure_ascii=False),
            )
            for metric in METRICS:
                value = result.get(metric)
                row[metric] = "" if value is None else value
            rows.append(row)
        if not found:
            row = _empty_row(audit)
            row.update(non_metric_status=native_status, geometry_status="NOT_RUN")
            rows.append(row)

    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    return rows


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--audit",
        type=Path,
        default=Path("outputs/background_ablation/data_audit.csv"),
    )
    parser.add_argument(
        "--non-metric-root",
        type=Path,
        default=Path("outputs/phase5_non_metric_reconstruction"),
    )
    parser.add_argument(
        "--automatic-root",
        type=Path,
        default=Path("outputs/partial_a4_background_auto"),
    )
    parser.add_argument(
        "--manual-root",
        type=Path,
        default=Path("outputs/partial_a4_background_manual"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("outputs/background_ablation_summary.csv"),
    )
    args = parser.parse_args(argv)
    rows = summarize(
        args.audit,
        args.non_metric_root,
        args.automatic_root,
        args.manual_root,
        args.output,
    )
    print(f"{len(rows)} rows written to {args.output.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
