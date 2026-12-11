#!/usr/bin/env python3
"""Extract voxelwise ALFF and within-run zALFF from DeepPrep resting-state BOLD."""

from __future__ import annotations

import argparse
import csv
import gzip
import json
import shutil
import sys
import tempfile
from pathlib import Path

import nibabel as nib
import numpy as np
from nibabel.processing import resample_from_to


DEFAULT_BOLD = Path('/mnt/share/GPUStore2/usersdir/linzhenzong/data/TMS/deepprep/BOLD')
MNI = 'MNI152NLin6Asym'
MOTION = ('trans_x', 'trans_y', 'trans_z', 'rot_x', 'rot_y', 'rot_z')
METHOD_VERSION = 1
QC_FIELDS = (
    'run', 'status', 'input', 'output', 'brain_mask', 'tr_seconds', 'tr_source',
    'tr_header_seconds', 'n_volumes', 'n_dropped', 'n_used',
    'duration_seconds', 'frequency_resolution_hz', 'n_band_bins',
    'actual_low_hz', 'actual_high_hz', 'design_rank', 'residual_dof',
    'mean_fd_mm', 'fraction_fd_gt_0_5', 'brain_voxels', 'lesion_voxels_removed',
    'valid_voxels', 'mean_alff', 'sd_alff', 'warning', 'error',
)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bold-root', type=Path, default=DEFAULT_BOLD)
    parser.add_argument('--out-root', type=Path,
                        help='Default: ALFF_DeepPrep next to the DeepPrep directory')
    parser.add_argument('--subject', help='Exact DeepPrep folder, e.g. sub-TMS001ses01')
    parser.add_argument('--session', help='Only process this visit, e.g. ses01 or ses-01')
    parser.add_argument('--space', choices=(MNI, 'T1w'), default=MNI,
                        help='MNI uses res-02 by default; T1w uses the native T1w output')
    parser.add_argument('--band', type=float, nargs=2, metavar=('LOW', 'HIGH'),
                        default=(0.01, 0.08), help='Inclusive frequency band in Hz')
    parser.add_argument('--tr', type=float, help='Override TR in seconds for all selected runs')
    parser.add_argument('--brain-mask-root', type=Path,
                        help='Look here for restored run-specific masks when missing from BOLD; mirror the BOLD directory layout')
    parser.add_argument('--drop-first', type=int, default=0,
                        help='Minimum leading frames to remove; also honors initial non-steady-state flags')
    parser.add_argument('--exclude-lesion', action='store_true',
                        help='Require and subtract the anatomical lesion mask in the chosen space')
    parser.add_argument('--stroke-tissue-columns', nargs=2, metavar=('WM', 'CSF'),
                        help='Use these exact columns from the matched stroke_confounds TSV in place of standard WM/CSF')
    parser.add_argument('--scratch-dir', type=Path,
                        help='Directory for one temporarily uncompressed BOLD file (default: system temp)')
    parser.add_argument('--dry-run', action='store_true',
                        help='Validate file pairing, metadata, masks, and regressors without reading the 4D data')
    args = parser.parse_args()
    low, high = map(float, args.band)
    if not np.isfinite(high) or not 0 < low < high:
        parser.error('--band must satisfy 0 < LOW < HIGH')
    if args.tr is not None and (not np.isfinite(args.tr) or args.tr <= 0):
        parser.error('--tr must be positive and finite')
    if args.drop_first < 0:
        parser.error('--drop-first cannot be negative')
    if args.subject:
        subject_label = args.subject.removeprefix('sub-')
        if not subject_label.isalnum():
            parser.error('--subject must be a DeepPrep sub- folder name')
        args.subject = f'sub-{subject_label}'
    if args.session is not None:
        args.session = args.session.removeprefix('ses-').removeprefix('ses')
        if not args.session.isalnum():
            parser.error('--session must be a BIDS visit label such as ses01 or ses-01')
    if args.stroke_tissue_columns and len(set(args.stroke_tissue_columns)) != 2:
        parser.error('--stroke-tissue-columns requires two distinct column names')

    root = args.bold_root.resolve()
    if not root.is_dir():
        parser.error(f'BOLD directory is not accessible: {root}')
    args.bold_root = root
    if args.brain_mask_root is not None:
        args.brain_mask_root = args.brain_mask_root.resolve()
        if not args.brain_mask_root.is_dir():
            parser.error(f'--brain-mask-root does not exist: {args.brain_mask_root}')
    args.out_root = (args.out_root or root.parent.parent / 'ALFF_DeepPrep').resolve()
    if args.out_root.is_relative_to(root):
        parser.error('--out-root must be outside the input BOLD tree')
    if args.scratch_dir is not None and not args.scratch_dir.is_dir():
        parser.error(f'--scratch-dir does not exist: {args.scratch_dir}')
    return args


def nifti_stem(path):
    return path.name.removesuffix('.gz').removesuffix('.nii')


def nifti_files(directory, stem):
    paths = [directory / f'{stem}{extension}' for extension in ('.nii.gz', '.nii')]
    return [path for path in paths if path.is_file()]


def matching_nifti(directory, stem):
    present = nifti_files(directory, stem)
    if len(present) != 1:
        raise ValueError(f'Expected exactly one NIfTI for {directory / stem}; found {len(present)}')
    return present[0]


def brain_mask_for_run(func, prefix, space_tag, args):
    directories = [func]
    if args.brain_mask_root is not None:
        directories.append(args.brain_mask_root / func.relative_to(args.bold_root))
    tags = [space_tag]
    if args.space == MNI:
        # Retain the original preference so existing outputs use the same mask as before.
        tags.extend((f'space-{MNI}', f'space-{MNI}_res-2'))
    for directory in directories:
        for tag in tags:
            mask_stem = f'{prefix}_{tag}_desc-brain_mask'
            found = nifti_files(directory, mask_stem)
            if len(found) > 1:
                raise ValueError(f'Multiple copies of BOLD brain mask: {directory / mask_stem}')
            if found:
                return found[0]

    searched = ', '.join(str(directory) for directory in directories)
    expected = ', '.join(f'{prefix}_{tag}_desc-brain_mask.nii[.gz]' for tag in tags)
    nearby = sorted({
        path.name for directory in directories for path in directory.glob(f'{prefix}*mask.nii*')
        if path.is_file() and path.name.endswith(('.nii', '.nii.gz'))
    })
    nearby_note = f'. Other masks in those folders: {", ".join(nearby)}' if nearby else ''
    raise ValueError(f'Missing BOLD brain mask. Checked {searched} for {expected}{nearby_note}')


def read_bold_sidecar(path):
    if not path.is_file():
        return {}, None, ''
    try:
        metadata = json.loads(path.read_text(encoding='utf-8-sig'))
        if not isinstance(metadata, dict):
            raise ValueError('expected a JSON object')
    except ValueError as exc:
        return {}, None, f'Invalid BOLD sidecar {path}: {exc}'
    if 'RepetitionTime' not in metadata:
        return metadata, None, ''
    try:
        tr = float(metadata['RepetitionTime'])
        if np.isfinite(tr) and tr > 0:
            return metadata, tr, ''
    except (ValueError, TypeError, OverflowError):
        pass
    return metadata, None, f'Invalid RepetitionTime in {path}: expected a positive value in seconds'


def get_tr(bold, sidecar, override, t1w_sidecar=None):
    units = {'sec': 1.0, 'msec': 1e-3, 'usec': 1e-6}
    time_unit = bold.header.get_xyzt_units()[1]
    header_tr = float(bold.header.get_zooms()[3]) * units[time_unit] if time_unit in units else None
    if header_tr is not None and (not np.isfinite(header_tr) or header_tr <= 0):
        header_tr = None

    metadata, json_tr, issue = read_bold_sidecar(sidecar)
    used_sidecar = None
    t1w_metadata = {}
    t1w_tr = None
    if override is None and json_tr is None and t1w_sidecar is not None and (issue or header_tr is None):
        t1w_metadata, t1w_tr, t1w_issue = read_bold_sidecar(t1w_sidecar)
        issue = ' | '.join(note for note in (issue, t1w_issue) if note)

    if override is not None:
        tr, source = override, 'override'
    elif json_tr is not None:
        tr, source = json_tr, 'json'
    elif t1w_tr is not None:
        if header_tr is not None and not np.isclose(t1w_tr, header_tr, rtol=1e-4, atol=1e-6):
            raise ValueError(f'TR from {t1w_sidecar} ({t1w_tr:g} s) conflicts with the MNI NIfTI header '
                             f'({header_tr:g} s). Verify this scan and supply --tr in seconds')
        tr, source, used_sidecar = t1w_tr, 't1w_json', t1w_sidecar
    else:
        tr, source = header_tr, 'nifti_header'
    if tr is None or not np.isfinite(tr) or tr <= 0:
        detail = f'{issue}. ' if issue else ''
        raise ValueError(f'{detail}No valid TR from {sidecar} or NIfTI header. '
                         'Verify this scan in the acquisition metadata and supply --tr in seconds')
    for timing_metadata in (metadata, t1w_metadata):
        if 'VolumeTiming' not in timing_metadata:
            continue
        timing = np.asarray(timing_metadata['VolumeTiming'], dtype=float)
        if timing.shape != (bold.shape[3],) or not np.isfinite(timing).all() or not np.allclose(
            np.diff(timing), tr, rtol=1e-4, atol=1e-6
        ):
            raise ValueError('VolumeTiming does not describe regular sampling at the selected TR')
    if used_sidecar is not None:
        note = f'Used TR from same-run T1w BOLD sidecar {used_sidecar} ({tr:g} s)'
    else:
        note = f'Used TR from {source} ({tr:g} s)' if issue else ''
    return tr, source, header_tr, ' | '.join(part for part in (issue, note) if part), used_sidecar


def read_confounds(path, n_volumes):
    with path.open(newline='', encoding='utf-8-sig') as handle:
        reader = csv.DictReader(handle, delimiter='\t')
        columns = reader.fieldnames or []
        if len(set(columns)) != len(columns):
            raise ValueError(f'Duplicate confound column names: {path}')
        rows = list(reader)
    if len(rows) != n_volumes or any(None in row or None in row.values() for row in rows):
        raise ValueError(f'{path}: expected {n_volumes} complete TSV rows, read {len(rows)}')
    return columns, rows


def column_values(columns, rows, names):
    missing = [name for name in names if name not in columns]
    if missing:
        raise ValueError(f'Missing confound columns: {", ".join(missing)}')
    missing_values = {'', 'na', 'n/a', 'nan'}
    return np.asarray([
        [np.nan if row[name].strip().lower() in missing_values else float(row[name]) for name in names]
        for row in rows
    ])


def design_basis(confounds_path, stroke_path, n_volumes, args):
    columns, rows = read_confounds(confounds_path, n_volumes)
    initial_flags = [name for name in columns if name.startswith(
        ('non_steady_state_outlier', 'non_steadv_state_outlier')
    )]
    n_initial = 0
    if initial_flags:
        flags = column_values(columns, rows, initial_flags)
        if not np.isin(flags, [0, 1]).all():
            raise ValueError('Non-steady-state outlier columns must contain 0 or 1')
        flagged = np.flatnonzero(flags.any(axis=1))
        n_initial = len(flagged)
        if not np.array_equal(flagged, np.arange(n_initial)):
            raise ValueError('Non-steady-state flags are not a contiguous prefix of the run')
    drop = max(args.drop_first, n_initial)
    n_used = n_volumes - drop
    if n_used < 3:
        raise ValueError(f'Only {n_used} volumes would remain after initial-frame removal')

    motion = column_values(columns, rows[drop:], MOTION)
    derivative = np.diff(motion, axis=0, prepend=motion[:1])
    motion12 = np.column_stack((motion, derivative))
    if stroke_path is None:
        tissue_names = ('white_matter', 'csf')
        tissue = column_values(columns, rows[drop:], tissue_names)
    else:
        tissue_names = tuple(args.stroke_tissue_columns)
        tissue_columns, tissue_rows = read_confounds(stroke_path, n_volumes)
        tissue = column_values(tissue_columns, tissue_rows[drop:], tissue_names)

    design = np.column_stack((np.linspace(-1, 1, n_used), motion12, motion12**2, tissue))
    if not np.isfinite(design).all():
        raise ValueError('Retained motion and tissue regressors contain non-finite values')
    design -= design.mean(axis=0)
    norm = np.linalg.norm(design, axis=0)
    varying = norm > 0
    scaled = np.column_stack((np.ones(n_used) / np.sqrt(n_used), design[:, varying] / norm[varying]))
    left, singular, _ = np.linalg.svd(scaled, full_matrices=False)
    rank = np.count_nonzero(singular > singular[0] * max(scaled.shape) * np.finfo(float).eps)
    if n_used - rank < 2:
        raise ValueError(f'Only {n_used - rank} residual degrees of freedom after regression')

    qc = {'n_dropped': drop, 'n_used': n_used, 'design_rank': int(rank),
          'residual_dof': int(n_used - rank), 'n_non_steady_state_frames': n_initial}
    if 'framewise_displacement' in columns:
        fd = column_values(columns, rows[drop + 1:], ('framewise_displacement',)).ravel()
        fd = fd[np.isfinite(fd)]
        if fd.size:
            qc.update(mean_fd_mm=float(fd.mean()), fraction_fd_gt_0_5=float((fd > 0.5).mean()))
    return left[:, :rank], tissue_names, qc


def mask_grid(path, bold, allow_resample=False):
    image = nib.load(path)
    if len(image.shape) != 3:
        raise ValueError(f'Mask must be 3D: {path}')
    mask = np.asarray(image.dataobj)
    if not np.isfinite(mask).all() or not np.isin(mask, [0, 1]).all():
        raise ValueError(f'Mask must be finite and binary (0/1): {path}')
    same_grid = image.shape == bold.shape[:3] and np.allclose(image.affine, bold.affine, atol=1e-3, rtol=0)
    if same_grid:
        return mask.astype(bool), False, int(np.count_nonzero(mask))
    if not allow_resample:
        raise ValueError(f'BOLD brain mask grid or affine differs from BOLD: {path}')
    resampled = resample_from_to(image, (bold.shape[:3], bold.affine), order=0)
    return np.asarray(resampled.dataobj) > 0, True, int(np.count_nonzero(mask))


def measure_alff(path, mask, drop, basis, band_bins):
    image = nib.load(path, mmap='r')
    proxy = image.dataobj
    n_volumes = image.shape[3]
    n_used = n_volumes - drop
    voxels = proxy.get_unscaled().reshape((-1, n_volumes), order='F')
    indices = np.flatnonzero(mask.ravel(order='F'))
    values = np.full(mask.size, np.nan)
    # Bound FFT work arrays by the number of retained time points.
    chunk_size = min(4096, max(1, 2_000_000 // n_used))
    for start in range(0, len(indices), chunk_size):
        rows = indices[start:start + chunk_size]
        signal = np.ascontiguousarray(voxels[rows, drop:], dtype=np.float64)
        finite = np.isfinite(signal).all(axis=1)
        signal = signal[finite]
        # Center in the stored units first; a constant NIfTI intercept cancels under centering.
        signal -= signal.mean(axis=1, keepdims=True)
        signal *= float(proxy.slope)
        scale = np.linalg.norm(signal, axis=1)
        signal -= (signal @ basis) @ basis.T
        usable = np.linalg.norm(signal, axis=1) > 1e-10 * scale
        amplitude = np.abs(np.fft.rfft(signal[usable], axis=1)) / n_used
        # Convert to one-sided sinusoid amplitudes; an even-length Nyquist bin is unique.
        amplitude[:, 1:] *= 2
        if n_used % 2 == 0:
            amplitude[:, -1] *= 0.5
        values[rows[finite][usable]] = amplitude[:, band_bins].mean(axis=1)
    return values.reshape(mask.shape, order='F')


def write_map(data, reference, path, dtype):
    header = reference.header.copy()
    header.set_data_dtype(dtype)
    header.set_xyzt_units(t='unknown')
    header.set_intent('none')
    image = reference.__class__(data.astype(dtype), reference.affine, header)
    image.header.set_slope_inter(1, 0)
    nib.save(image, path)


def reuse_existing(dest, qc_name, files, parameters, qc):
    if not dest.exists():
        return False
    report = dest / qc_name
    if report.is_file() and all((dest / name).is_file() for name in files):
        try:
            saved = json.loads(report.read_text(encoding='utf-8'))
            if not isinstance(saved, dict):
                raise ValueError('expected a JSON object')
        except ValueError as exc:
            raise ValueError(f'Invalid existing ALFF QC report {report}: {exc}') from exc
        if saved.get('parameters') == parameters and saved.get('status') == 'ok':
            qc.update(saved, status='existing', output=str(dest))
            return True
    raise ValueError(f'Existing output differs from these inputs or settings; use a new --out-root: {dest}')


def run_one(path, prefix, space_tag, args, qc):
    bold = nib.load(path)
    if len(bold.shape) != 4:
        raise ValueError('Expected a 4D BOLD NIfTI')
    sidecar = path.with_name(f'{nifti_stem(path)}.json')
    brain_path = brain_mask_for_run(path.parent, prefix, space_tag, args)
    qc['brain_mask'] = str(brain_path)
    confounds = path.with_name(f'{prefix}_desc-confounds_timeseries.tsv')
    stroke = (path.parent / 'stroke_confounds' / f'{prefix}_desc-stroke_confounds.tsv'
              if args.stroke_tissue_columns else None)

    t1w_sidecar = path.with_name(f'{prefix}_space-T1w_desc-preproc_bold.json') if args.space == MNI else None
    tr, tr_source, header_tr, tr_note, used_sidecar = get_tr(bold, sidecar, args.tr, t1w_sidecar)
    qc.update(tr_seconds=tr, tr_source=tr_source, tr_header_seconds=header_tr, n_volumes=bold.shape[3])
    warnings = [tr_note] if tr_note else []
    if header_tr is not None and not np.isclose(tr, header_tr, rtol=1e-4, atol=1e-6):
        warnings.append('Selected TR differs from the NIfTI header TR')
    basis, tissue_names, design_qc = design_basis(confounds, stroke, bold.shape[3], args)
    qc.update(design_qc)
    if 'mean_fd_mm' not in qc:
        warnings.append('Framewise displacement unavailable')
    n_used = qc['n_used']
    low, high = args.band
    nyquist = 0.5 / tr
    if high > nyquist and not np.isclose(high, nyquist, rtol=1e-7, atol=0):
        raise ValueError(f'Upper band edge {high:g} Hz exceeds Nyquist ({nyquist:g} Hz)')
    frequency = np.fft.rfftfreq(n_used, d=tr)
    at_or_above = (frequency >= low) | np.isclose(frequency, low, rtol=1e-7, atol=0)
    at_or_below = (frequency <= high) | np.isclose(frequency, high, rtol=1e-7, atol=0)
    band = (frequency > 0) & at_or_above & at_or_below
    if not band.any():
        raise ValueError(f'No discrete Fourier bins in the requested band [{low:g}, {high:g}] Hz')
    qc.update(duration_seconds=n_used * tr, frequency_resolution_hz=1 / (n_used * tr),
              n_band_bins=int(band.sum()), actual_low_hz=float(frequency[band][0]),
              actual_high_hz=float(frequency[band][-1]))
    if qc['frequency_resolution_hz'] > low * (1 + 1e-7):
        warnings.append('Frequency resolution is coarser than the lower band edge')

    brain, _, brain_voxels = mask_grid(brain_path, bold)
    qc.update(brain_voxels=brain_voxels, lesion_voxels_removed=0, lesion_resampled=False)
    lesion_path = None
    if args.exclude_lesion:
        anat_prefix = prefix.split('_task-', 1)[0]
        anat = path.parent.parent / 'anat'
        lesion_path = matching_nifti(anat, f'{anat_prefix}_{space_tag}_label-lesion_mask')
        lesion, resampled, lesion_voxels = mask_grid(lesion_path, bold, allow_resample=True)
        overlap = int((lesion & brain).sum())
        qc.update(lesion_voxels_removed=overlap, lesion_resampled=resampled,
                  lesion_input_voxels=lesion_voxels)
        if not overlap and lesion_voxels:
            raise ValueError(f'Nonempty lesion mask does not overlap the BOLD brain mask: {lesion_path}')
        if not lesion_voxels:
            warnings.append('Lesion mask is empty')
        brain &= ~lesion
    if brain.sum() < 2:
        raise ValueError('Fewer than two voxels remain in the brain mask')
    qc['warning'] = '; '.join(warnings)

    stem = f'{prefix}_{space_tag}'
    dest = args.out_root / path.parent.relative_to(args.bold_root) / stem
    qc['output'] = str(dest)
    if args.dry_run:
        qc['status'] = 'validated'
        return

    sources = [path, brain_path, confounds]
    sources.extend(p for p in (sidecar, stroke, lesion_path) if p is not None and p.is_file())
    if used_sidecar is not None:
        sources.append(used_sidecar)
    parameters = {
        'method_version': METHOD_VERSION, 'band_hz': list(args.band), 'tr_override_seconds': args.tr,
        'minimum_initial_drop': args.drop_first, 'exclude_lesion': args.exclude_lesion,
        'tissue_columns': list(tissue_names), 'stroke_tissue': stroke is not None,
        'sources': [{'path': str(p), 'size': p.stat().st_size, 'mtime_ns': p.stat().st_mtime_ns}
                    for p in sources],
    }
    qc_name = f'{stem}_desc-alff_qc.json'
    files = [f'{stem}_ALFF.nii.gz', f'{stem}_zALFF.nii.gz', f'{stem}_desc-alff_mask.nii.gz']
    if reuse_existing(dest, qc_name, files, parameters, qc):
        return

    if path.name.endswith('.gz'):
        with tempfile.TemporaryDirectory(prefix='tms-alff-', dir=args.scratch_dir) as scratch:
            uncompressed = Path(scratch) / 'bold.nii'
            expected_size = int(np.prod(bold.shape)) * bold.get_data_dtype().itemsize + int(bold.dataobj.offset)
            if shutil.disk_usage(scratch).free < expected_size:
                raise OSError(f'Insufficient scratch space: need {expected_size / 1024**3:.2f} GiB; use --scratch-dir')
            with gzip.open(path, 'rb') as source, uncompressed.open('wb') as target:
                shutil.copyfileobj(source, target, length=4 * 1024 * 1024)
            alff = measure_alff(uncompressed, brain, qc['n_dropped'], basis, band)
    else:
        alff = measure_alff(path, brain, qc['n_dropped'], basis, band)

    valid = np.isfinite(alff)
    if valid.sum() < 2:
        raise ValueError('Fewer than two voxels have finite ALFF after nuisance regression')
    mean, sd = alff[valid].mean(), alff[valid].std(ddof=0)
    if sd <= np.finfo(float).eps * abs(mean):
        raise ValueError('ALFF has zero spatial variance within the analysis mask')
    zalff = np.zeros_like(alff)
    zalff[valid] = (alff[valid] - mean) / sd
    alff[~valid] = 0
    qc.update(status='ok', valid_voxels=int(valid.sum()), mean_alff=float(mean), sd_alff=float(sd),
              parameters=parameters, standardization_ddof=0,
              nuisance_model='intercept, linear trend, 24 motion terms derived after trimming, WM, CSF',
              fft_zero_padding=False, temporal_bandpass=False, additional_spatial_smoothing=False,
              amplitude_definition='Mean band amplitude from one-sided abs(DFT)/N, doubled except DC and Nyquist')

    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.alff-', dir=dest.parent) as staging:
        completed = Path(staging) / stem
        completed.mkdir()
        write_map(alff, bold, completed / files[0], np.float32)
        write_map(zalff, bold, completed / files[1], np.float32)
        write_map(valid, bold, completed / files[2], np.uint8)
        (completed / qc_name).write_text(json.dumps(qc, indent=2, allow_nan=False) + '\n', encoding='utf-8')
        try:
            completed.rename(dest)
        except OSError:
            if not reuse_existing(dest, qc_name, files, parameters, qc):
                raise


def save_summary(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode='w', newline='', encoding='utf-8', dir=path.parent,
                                     prefix='.alff-qc-', delete=False) as temp:
        temp_path = Path(temp.name)
        try:
            writer = csv.DictWriter(temp, fieldnames=QC_FIELDS, delimiter='\t', extrasaction='ignore')
            writer.writeheader()
            writer.writerows(rows)
            temp.close()
            temp_path.replace(path)
        finally:
            temp.close()
            temp_path.unlink(missing_ok=True)


def functional_dirs(subject, session):
    nested = sorted(path for path in subject.glob('ses-*') if path.is_dir())
    if session is not None:
        directories = [path / 'func' for path in nested if path.name == f'ses-{session}']
        # The TMS derivative folders also encode the visit in the subject label.
        if subject.name.endswith(f'ses{session}') and ((subject / 'func').is_dir() or not nested):
            directories.insert(0, subject / 'func')
        return directories
    directories = [path / 'func' for path in nested]
    if (subject / 'func').is_dir() or not directories:
        directories.insert(0, subject / 'func')
    return directories


def main():
    args = parse_args()
    space_tag = f'space-{MNI}_res-02' if args.space == MNI else 'space-T1w'
    suffix = f'_{space_tag}_desc-preproc_bold'
    subjects = [args.bold_root / args.subject] if args.subject else sorted(args.bold_root.glob('sub-*'))
    rows = []
    for subject in subjects:
        if not subject.is_dir() and not args.subject:
            continue
        for func in functional_dirs(subject, args.session):
            scan = '_'.join(func.parent.relative_to(args.bold_root).parts)
            prefix_pattern = scan if args.session is not None else subject.name
            pattern = f'{prefix_pattern}_*task-rest*{suffix}.nii*'
            paths = {nifti_stem(p): p for p in sorted(func.glob(pattern))
                     if p.name.endswith(('.nii', '.nii.gz')) and '_task-rest_' in p.name
                     and (args.session is None or func.parent != subject or '_ses-' not in p.name)}
            if not paths:
                error = f'No task-rest {space_tag} preprocessed BOLD found in {func}'
                rows.append({'run': scan, 'status': 'error', 'input': str(func), 'error': error})
                print(error, file=sys.stderr, flush=True)
            for stem in paths:
                prefix = stem.removesuffix(suffix)
                qc = {'run': prefix, 'input': str(paths[stem])}
                try:
                    path = matching_nifti(func, stem)
                    run_one(path, prefix, space_tag, args, qc)
                    print(f"{qc['status']} {prefix}: TR={qc['tr_seconds']:g} s, "
                          f"retained={qc['n_used']}, band bins={qc['n_band_bins']}", flush=True)
                    if qc.get('warning'):
                        print(f"  {qc['warning']}", flush=True)
                except (OSError, EOFError, ValueError, TypeError, np.linalg.LinAlgError,
                        nib.filebasedimages.ImageFileError, nib.spatialimages.HeaderDataError) as exc:
                    qc.update(status='error', error=str(exc))
                    print(f'error {prefix}: {exc}', file=sys.stderr, flush=True)
                rows.append(qc)
    if not rows:
        visit = f' for ses{args.session}' if args.session is not None else ''
        print(f'No scans found{visit} under {args.bold_root}', file=sys.stderr)
        return 1
    if not args.dry_run:
        subject_suffix = f'_{args.subject}' if args.subject else ''
        session_suffix = f'_ses{args.session}' if args.session is not None else ''
        summary = args.out_root / f'alff_qc_{space_tag}{subject_suffix}{session_suffix}.tsv'
        save_summary(summary, rows)
        print(f'QC: {summary}')
    errors = sum(row['status'] == 'error' for row in rows)
    print(f'{len(rows) - errors} successful, {errors} failed')
    return int(errors > 0)


if __name__ == '__main__':
    sys.exit(main())
