#!/usr/bin/env python3
"""Run TMS baseline ALFF/zALFF and export the completed scans as 4S156 means."""

from __future__ import annotations

import argparse
from pathlib import Path
import subprocess
import sys

from extract_tms_alff import DEFAULT_BOLD, MNI
from extract_tms_alff_4s156 import load_atlas, read_labels


DEFAULT_OUTPUT = Path('/data02/linzhenzong/GB2/Pan-neuro/TMS_ses01_ALFF')
SESSION = 'ses01'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bold-root', type=Path, default=DEFAULT_BOLD)
    parser.add_argument('--output-root', type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument('--brain-mask-root', type=Path, help='Optional root for recovered same-run MNI masks')
    parser.add_argument('--atlas-dir', type=Path, help='Folder containing the MNI 4S156 image and lookup table')
    parser.add_argument('--scratch-dir', type=Path, help='Optional location for temporary uncompressed BOLD')
    args = parser.parse_args()

    script_dir = Path(__file__).resolve().parent
    atlas_dir = args.atlas_dir or script_dir / 'AtlasPack_4S156'
    atlas = atlas_dir / f'tpl-{MNI}_atlas-4S156Parcels_res-01_dseg.nii.gz'
    labels = atlas_dir / 'atlas-4S156Parcels_dseg.tsv'
    if not args.bold_root.is_dir():
        parser.error(f'BOLD directory is not accessible: {args.bold_root}')
    if args.output_root.resolve().is_relative_to(args.bold_root.resolve()):
        parser.error('--output-root must be outside the input BOLD tree')
    try:
        read_labels(labels)
        load_atlas(atlas)
        args.output_root.mkdir(parents=True, exist_ok=True)
    except (OSError, ValueError, TypeError) as exc:
        parser.error(str(exc))

    voxel_dir = args.output_root / 'voxelwise'
    roi_dir = args.output_root / '4S156'
    voxel_command = [
        sys.executable, str(script_dir / 'extract_tms_alff.py'), '--session', SESSION,
        '--bold-root', str(args.bold_root), '--out-root', str(voxel_dir),
    ]
    if args.brain_mask_root is not None:
        voxel_command.extend(['--brain-mask-root', str(args.brain_mask_root)])
    if args.scratch_dir is not None:
        voxel_command.extend(['--scratch-dir', str(args.scratch_dir)])

    voxel = subprocess.run(voxel_command, check=False)
    qc = voxel_dir / f'alff_qc_space-{MNI}_res-02_{SESSION}.tsv'
    if voxel.returncode not in (0, 1) or not qc.is_file():
        return voxel.returncode or 1

    roi = subprocess.run([
        sys.executable, str(script_dir / 'extract_tms_alff_4s156.py'), '--session', SESSION,
        '--alff-root', str(voxel_dir), '--atlas', str(atlas), '--labels', str(labels),
        '--out-dir', str(roi_dir),
    ], check=False)
    if voxel.returncode == 1 and roi.returncode == 0:
        print(f'4S156 export finished for successful ses01 runs. See the voxel QC for failures: {qc}', flush=True)
    return roi.returncode or voxel.returncode


if __name__ == '__main__':
    sys.exit(main())
