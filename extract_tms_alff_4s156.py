#!/usr/bin/env python3
"""Summarize completed TMS ALFF and zALFF maps within 4S156 parcels."""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
import tempfile
from functools import lru_cache
from pathlib import Path

import nibabel as nib
import numpy as np
from nibabel.processing import resample_from_to


TEMPLATE = 'MNI152NLin6Asym'
SPACE_SUFFIX = f'_space-{TEMPLATE}_res-02'
QC_SUFFIX = '_desc-alff_qc.json'
ROI_IDS = tuple(range(1, 157))
FIELDS = (
    'scan_id', 'subject_id', 'session', 'run_id', 'roi_label', 'roi_name',
    'ALFF', 'zALFF', 'n_valid_voxels', 'n_atlas_voxels', 'coverage_fraction',
)


def read_labels(path):
    with path.open(encoding='utf-8-sig', newline='') as handle:
        reader = csv.DictReader(handle, delimiter='\t')
        if not {'index', 'label'}.issubset(reader.fieldnames or []):
            raise ValueError(f'4S156 lookup table must contain index and label columns: {path}')
        labels = {}
        for row in reader:
            index = int(row['index'])
            label = row['label'].strip()
            if index in labels or not label:
                raise ValueError(f'Duplicate index or empty label in {path}: {index}')
            labels[index] = label
    if sorted(labels) != list(ROI_IDS):
        raise ValueError(f'4S156 lookup table must have all 156 labels (1–156): {path}')
    return labels


def load_atlas(path):
    if path.name.startswith('tpl-') and not path.name.startswith(f'tpl-{TEMPLATE}_'):
        raise ValueError(f'Choose the {TEMPLATE} 4S156 atlas: {path}')
    atlas = nib.load(path)
    if len(atlas.shape) != 3:
        raise ValueError(f'Atlas must be 3D: {path}')
    unique = np.unique(np.asarray(atlas.dataobj))
    if not np.array_equal(unique, np.arange(len(ROI_IDS) + 1)):
        raise ValueError(f'Atlas must contain integer region IDs 1–156 and background 0: {path}')
    return atlas


def scan_entities(run_id):
    subject, *entities = run_id.split('_')
    session = next((value.removeprefix('ses-') for value in entities if value.startswith('ses-')), '')
    if session:
        return f'{subject}_ses-{session}', subject.removeprefix('sub-'), f'ses{session}'
    flat = re.fullmatch(r'sub-(TMS\d+)(ses\d+)', subject)
    if flat is not None:
        return subject, flat[1], flat[2]
    return subject, subject.removeprefix('sub-'), ''


def extract_regions(report, labels, atlas_on_grid):
    qc = json.loads(report.read_text(encoding='utf-8'))
    if not isinstance(qc, dict) or qc.get('status') != 'ok':
        raise ValueError(f'Expected a completed per-run QC report: {report}')
    stem = report.name.removesuffix(QC_SUFFIX)
    run_id = stem.removesuffix(SPACE_SUFFIX)
    scan_id, subject_id, session = scan_entities(run_id)
    if qc.get('run') != run_id:
        raise ValueError(f'QC run ID does not match the filename: {report}')

    # Find maps beside the report, since the directory may have been moved.
    paths = [report.with_name(f'{stem}_{suffix}.nii.gz') for suffix in ('ALFF', 'zALFF', 'desc-alff_mask')]
    alff, zalff, mask = [nib.load(path) for path in paths]
    if len(alff.shape) != 3 or not np.isfinite(alff.affine).all():
        raise ValueError(f'Expected a 3D ALFF map with a finite affine: {paths[0]}')
    for image, path in zip((zalff, mask), paths[1:]):
        if image.shape != alff.shape or not np.allclose(image.affine, alff.affine, atol=1e-3, rtol=0):
            raise ValueError(f'Map shape or affine differs from ALFF: {path}')

    mask_data = np.asarray(mask.dataobj)
    if not np.isin(mask_data, [0, 1]).all():
        raise ValueError(f'Expected a binary valid-voxel mask: {paths[2]}')
    valid = mask_data == 1
    if qc.get('valid_voxels') != int(valid.sum()):
        raise ValueError(f'Valid-voxel count differs from QC report: {paths[2]}')

    parcels, atlas_counts = atlas_on_grid(alff.shape, tuple(alff.affine.ravel()))
    included = valid & (parcels > 0)
    if not included.any():
        raise ValueError(f'No overlap between valid voxels and 4S156: {paths[2]}')
    region = parcels[included]
    counts = np.bincount(region, minlength=len(ROI_IDS) + 1)
    sums = []
    for image, path in zip((alff, zalff), paths[:2]):
        values = image.get_fdata()[included]
        if not np.isfinite(values).all():
            raise ValueError(f'Nonfinite values in the valid ROI voxels: {path}')
        sums.append(np.bincount(region, weights=values, minlength=len(ROI_IDS) + 1))

    rows = []
    for index in ROI_IDS:
        n_valid, n_atlas = int(counts[index]), int(atlas_counts[index])
        rows.append({
            'scan_id': scan_id, 'subject_id': subject_id, 'session': session, 'run_id': run_id,
            'roi_label': index, 'roi_name': labels[index],
            'ALFF': sums[0][index] / n_valid if n_valid else 'NA',
            'zALFF': sums[1][index] / n_valid if n_valid else 'NA',
            'n_valid_voxels': n_valid, 'n_atlas_voxels': n_atlas,
            'coverage_fraction': n_valid / n_atlas if n_atlas else 'NA',
        })
    return rows


def write_tsv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.roi-', dir=path.parent) as temp:
        staged = Path(temp) / path.name
        with staged.open('w', encoding='utf-8', newline='') as handle:
            writer = csv.DictWriter(handle, fieldnames=FIELDS, delimiter='\t', lineterminator='\n')
            writer.writeheader()
            writer.writerows(rows)
        staged.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--alff-root', type=Path, required=True, help='ALFF_DeepPrep output folder')
    parser.add_argument('--atlas', type=Path, required=True, help=f'4S156 NIfTI in {TEMPLATE} space')
    parser.add_argument('--labels', type=Path, required=True, help='atlas-4S156Parcels_dseg.tsv')
    parser.add_argument('--out-dir', type=Path, help='Default: ALFF_4S156 next to the ALFF input folder')
    parser.add_argument('--session', help='Only summarize this visit, e.g. ses01 or ses-01')
    args = parser.parse_args()
    if args.session is not None:
        session = args.session.removeprefix('ses-').removeprefix('ses')
        if not session.isalnum():
            parser.error('--session must be a BIDS visit label such as ses01 or ses-01')
        args.session = f'ses{session}'
    alff_root = args.alff_root.resolve()
    if not alff_root.is_dir():
        parser.error(f'ALFF folder does not exist: {alff_root}')
    out_dir = (args.out_dir or alff_root.parent / 'ALFF_4S156').resolve()

    try:
        labels = read_labels(args.labels)
        atlas = load_atlas(args.atlas)
    except (OSError, ValueError, TypeError, nib.filebasedimages.ImageFileError) as exc:
        parser.error(str(exc))

    @lru_cache(maxsize=4)
    def atlas_on_grid(shape, affine_elements):
        affine = np.asarray(affine_elements).reshape(4, 4)
        resampled = resample_from_to(atlas, (shape, affine), order=0)
        parcels = np.asarray(resampled.dataobj, dtype=np.int16)
        counts = np.bincount(parcels.ravel(), minlength=len(ROI_IDS) + 1)
        return parcels, counts

    reports = sorted(alff_root.rglob(f'*{SPACE_SUFFIX}{QC_SUFFIX}'))
    all_rows = []
    successful = failed = 0
    for report in reports:
        relative = report.relative_to(alff_root)
        if not relative.parts[0].startswith('sub-') or any(part.startswith('.alff-') for part in relative.parts):
            continue
        run_id = report.name.removesuffix(QC_SUFFIX).removesuffix(SPACE_SUFFIX)
        if args.session is not None and scan_entities(run_id)[2] != args.session:
            continue
        try:
            rows = extract_regions(report, labels, atlas_on_grid)
            write_tsv(out_dir / relative.parent / 'roi_local_metrics.tsv', rows)
            all_rows.extend(rows)
            successful += 1
            covered = sum(row['n_valid_voxels'] > 0 for row in rows)
            print(f"ok {rows[0]['run_id']}: {covered}/{len(ROI_IDS)} ROIs with data", flush=True)
        except (OSError, EOFError, ValueError, TypeError, np.linalg.LinAlgError,
                nib.filebasedimages.ImageFileError, nib.spatialimages.HeaderDataError) as exc:
            failed += 1
            print(f'error {relative}: {exc}', file=sys.stderr, flush=True)
    if successful:
        summary = out_dir / 'alff_4s156_long.tsv'
        write_tsv(summary, all_rows)
        print(f'{successful} scans, {len(all_rows)} ROI rows, {failed} failed. Output: {summary}')
    else:
        print(f'No completed {TEMPLATE} ALFF scans could be summarized under {alff_root}', file=sys.stderr)
    return int(failed > 0 or successful == 0)


if __name__ == '__main__':
    sys.exit(main())
