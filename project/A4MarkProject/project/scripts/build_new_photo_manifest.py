"""Read-only inventory of datasets/MarkA4photos-new -> manifest.json.

Originals are never renamed, re-saved or modified. File-name quirks
(e.g. ``merdial.jpg``) are mapped to canonical view names inside the manifest.
Only the Python standard library and Pillow are required.

    python scripts/build_new_photo_manifest.py \
        --root D:/LQQ/FootTriRecon/datasets/MarkA4photos-new
"""
import argparse
import hashlib
import json
import re
from collections import defaultdict
from pathlib import Path

from PIL import ExifTags, Image

VIEWS = ('top', 'medial', 'lateral')
# Misspelled / alternative file stems seen in the data -> canonical view.
VIEW_ALIASES = {'top': 'top', 'medial': 'medial', 'merdial': 'medial', 'lateral': 'lateral'}
EXIF_KEYS = ('FocalLength', 'FocalLengthIn35mmFilm', 'DigitalZoomRatio', 'ExposureTime',
             'ISOSpeedRatings', 'FNumber', 'ExifImageWidth', 'ExifImageHeight',
             'SubsecTimeOriginal', 'CompositeImage')


def sha256(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def clean(value):
    if isinstance(value, bytes):
        return None
    if isinstance(value, tuple):
        return [clean(v) for v in value]
    if hasattr(value, 'numerator'):
        return round(float(value), 6)
    return value


def read_image(path, root):
    with Image.open(path) as image:
        width, height = image.size
        fmt = image.format
        exif = image.getexif()
        base = {ExifTags.TAGS.get(k, k): clean(v) for k, v in exif.items()}
        sub = {ExifTags.TAGS.get(k, k): clean(v) for k, v in exif.get_ifd(0x8769).items()}
    record_exif = {k: sub[k] for k in EXIF_KEYS if k in sub}
    record_exif['Orientation'] = base.get('Orientation')
    return dict(
        path=path.relative_to(root).as_posix(),
        filename=path.name,
        bytes=path.stat().st_size,
        sha256=sha256(path),
        width=width,
        height=height,
        capture_orientation='portrait' if height > width else 'landscape',
        file_format=fmt,
        has_exif=bool(sub),
        exif=record_exif,
    )


def parse_group(rel):
    # people1/leftfoot/leftfoot2
    subject, side_dir, take_dir = rel.parts
    side = 'left' if side_dir.startswith('left') else 'right'
    take = int(re.search(r'(\d+)$', take_dir).group(1))
    return subject, side, take


def build(root):
    root = root.resolve()
    groups = []
    for take_dir in sorted(p for p in root.glob('*/*/*') if p.is_dir()):
        subject, side, take = parse_group(take_dir.relative_to(root))
        views, unmapped, name_fixes = {}, [], []
        for image_path in sorted(take_dir.iterdir()):
            if image_path.suffix.lower() not in ('.jpg', '.jpeg'):
                continue
            view = VIEW_ALIASES.get(image_path.stem.lower())
            if view is None:
                unmapped.append(image_path.name)
                continue
            record = read_image(image_path, root)
            record['canonical_view'] = view
            if image_path.stem.lower() != view:
                name_fixes.append(f'{image_path.name} -> {view}')
            views[view] = record
        groups.append(dict(group_id=take_dir.relative_to(root).as_posix(), subject=subject,
                           side=side, take=take, views=views, unmapped_files=unmapped,
                           filename_mappings=name_fixes))

    # file-level and group-level duplicate detection (first group in sort order is primary)
    seen_file = {}
    for group in groups:
        for view, record in group['views'].items():
            seen_file.setdefault(record['sha256'], []).append((group['group_id'], view))
    seen_group = {}
    for group in groups:
        signature = tuple(group['views'][v]['sha256'] if v in group['views'] else None for v in VIEWS)
        group['_signature'] = signature
        seen_group.setdefault(signature, []).append(group['group_id'])

    duplicate_sets = [dict(group_ids=ids,
                           kept=ids[0],
                           note='identical SHA-256 for all three views; count once in statistics')
                      for ids in seen_group.values() if len(ids) > 1]
    file_dupes_cross_group = [dict(sha256=h, members=[f'{g}:{v}' for g, v in members])
                              for h, members in seen_file.items()
                              if len({g for g, _ in members}) > 1]

    for group in groups:
        reasons, role = [], 'primary'
        views = group['views']
        missing = [v for v in VIEWS if v not in views]
        if missing:
            reasons.append(f'missing views: {missing}')
            role = 'unusable'
        ids = seen_group[group['_signature']]
        if len(ids) > 1 and ids[0] != group['group_id']:
            role = 'duplicate'
            reasons.append(f'identical to {ids[0]}')
        sizes = {(r['width'], r['height']) for r in views.values()}
        no_exif = [v for v, r in views.items() if not r['has_exif']]
        # same-orientation resolution (portrait photos are transposed, not a different resolution)
        long_sides = {max(r['width'], r['height']) for r in views.values()}
        if no_exif:
            reasons.append(f'no EXIF (likely re-compressed by a messenger): {no_exif}')
        if len(long_sides) > 1:
            reasons.append('resolution mixed inside group: '
                           + ', '.join(f"{v}={r['width']}x{r['height']}" for v, r in views.items()))
        if no_exif or len(long_sides) > 1:
            if role == 'primary':
                role = 'robustness_only'
        portrait = [v for v, r in views.items() if r['capture_orientation'] == 'portrait']
        zooms = {v: r['exif'].get('DigitalZoomRatio') for v, r in views.items() if r['has_exif']}
        eq35 = {v: r['exif'].get('FocalLengthIn35mmFilm') for v, r in views.items() if r['has_exif']}
        zoom_consistent = len({round(z, 3) for z in zooms.values() if z is not None}) <= 1
        # no reference ground truth exists yet: every usable group is a development sample
        if role == 'primary':
            split = 'dev'
        elif role == 'robustness_only':
            split = 'robustness_only'
        elif role == 'duplicate':
            split = f'duplicate_of:{ids[0]}'
        else:
            split = 'unusable'
        group.update(
            role=role,
            split=split,
            usable_for_acceptance=(role == 'primary'),   # kept for compatibility; means "usable", not "accepted"
            reasons=reasons,
            portrait_views=portrait,
            digital_zoom_by_view=zooms,
            focal_35mm_by_view=eq35,
            digital_zoom_consistent_in_group=zoom_consistent,
        )
        if not zoom_consistent:
            group['reasons'].append('DigitalZoomRatio differs between views (shared-intrinsics assumption at risk)')
        del group['_signature']

    counts = defaultdict(int)
    for group in groups:
        counts[group['role']] += 1
    return dict(
        schema_version=1,
        root='datasets/MarkA4photos-new',
        board='new board: datasets/MarkTable/marktable.pdf (10 mm chess squares, 30 mm diamond frame)',
        policy=dict(
            originals='read-only; never renamed or re-saved',
            duplicate='count once; later copies marked role=duplicate',
            robustness_only='compressed / no-EXIF / mixed-resolution groups; robustness tests only',
            split='no reference ground truth yet, so all usable groups are split=dev; '
                  'the acceptance split is assigned only after ground truth is delivered',
        ),
        summary=dict(groups=len(groups), role_counts=dict(counts),
                     images=sum(len(g['views']) for g in groups),
                     unique_acceptance_groups=counts['primary'],
                     unique_usable_groups=counts['primary'],
                     split_counts=dict(sorted({sp: sum(1 for g in groups if g['split'].split(':')[0] == sp)
                                               for sp in {g['split'].split(':')[0] for g in groups}}.items()))),
        duplicate_group_sets=duplicate_sets,
        cross_group_duplicate_files=file_dupes_cross_group,
        groups=groups,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--output', type=Path, default=None,
                        help='default: <root>/manifest.json')
    args = parser.parse_args()
    manifest = build(args.root)
    out = args.output or (args.root / 'manifest.json')
    out.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding='utf-8')
    print(json.dumps(manifest['summary'], indent=2))
    for group in manifest['groups']:
        flag = {'primary': ' ', 'duplicate': 'D', 'robustness_only': 'R', 'unusable': 'X'}[group['role']]
        print(f"[{flag}] {group['group_id']:34s} portrait={group['portrait_views']} "
              f"zoom={list(group['digital_zoom_by_view'].values())} {'; '.join(group['reasons'])}")
    print('wrote', out)


if __name__ == '__main__':
    main()
