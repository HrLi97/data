# -*- coding: utf-8 -*-
"""
Convert all videos listed in column 'vid_path' of an input CSV to 16 fps,
save the converted videos under a user-defined ROOT directory (not alongside originals),
preserving the relative path (either auto-detected common base or user-provided --rel-base).
Update 'vid_path' to point to the converted files, keep all other columns intact,
and write the result to a new CSV.

Usage (example):
  python convert_to_16fps_to_root_and_update_csv.py \
      --input-csv /mnt/cfs/shanhai/lihaoran/Data_process/pipeline_for_openhuman/tmp/filter_halfbody/ray_log/0922_5000.csv \
      --output-csv /mnt/cfs/shanhai/lihaoran/Data_process/pipeline_for_openhuman/tmp/filter_halfbody/ray_log/0922_5000_fps16.csv \
      --out-root /mnt/cfs/shanhai/lihaoran/Data_process/pipeline_for_openhuman/tmp/filter_halfbody/fps16_videos \
      --workers 4

Optional:
  --rel-base /mnt/cfs/shanhai/Datasets    # Keep tree relative to this base; if omitted, auto-detect common base.

Requirements:
  - ffmpeg available in PATH
  - pandas installed
"""

import argparse
import os
import sys
import subprocess
from pathlib import Path
from typing import Optional, Tuple, List

import pandas as pd


def has_ffmpeg() -> bool:
    try:
        subprocess.run(["ffmpeg", "-version"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
        return True
    except Exception:
        return False


def build_output_path_under_root(in_path: Path, out_root: Path, suffix: str, rel_base: Optional[Path]) -> Path:
    try:
        if rel_base is not None:
            rel = in_path.resolve().relative_to(rel_base.resolve())
        else:
            # No rel_base: place file directly under out_root (flat). Risk of collisions.
            rel = Path(in_path.name)
    except Exception:
        rel = Path(in_path.name)

    # Insert suffix before extension
    if rel.suffix:
        rel_out = rel.with_name(rel.stem + suffix + rel.suffix)
    else:
        rel_out = rel.with_name(rel.name + suffix + ".mp4")

    return out_root / rel_out


def ensure_parent(p: Path):
    p.parent.mkdir(parents=True, exist_ok=True)


def run_ffmpeg_convert(in_path: Path, out_path: Path, fps: int = 16, video_codec: str = "libx264",
                       crf: int = 18, preset: str = "veryfast", keep_audio_copy: bool = True,
                       overwrite: bool = True) -> Tuple[bool, Optional[str]]:
    """
    Convert video to target fps using ffmpeg. CFR via fps filter.
    """
    ensure_parent(out_path)

    cmd = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel", "error",
    ]
    if overwrite:
        cmd += ["-y"]
    else:
        cmd += ["-n"]

    cmd += [
        "-i", str(in_path),
        "-vf", f"fps={fps}",
        "-c:v", video_codec,
        "-pix_fmt", "yuv420p",
        "-crf", str(crf),
        "-preset", preset,
    ]

    if keep_audio_copy:
        cmd += ["-c:a", "copy"]
    else:
        cmd += ["-c:a", "aac", "-b:a", "128k"]

    cmd += [str(out_path)]

    try:
        result = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False, text=True)
        if result.returncode != 0:
            return False, result.stderr.strip() or "ffmpeg returned non-zero exit status"
        return True, None
    except FileNotFoundError:
        return False, "ffmpeg executable not found"
    except Exception as e:
        return False, str(e)


def auto_detect_rel_base(paths: List[Path]) -> Optional[Path]:
    """Auto-detect common base directory for a list of paths. Returns None if detection is not possible."""
    if not paths:
        return None
    # Ensure absolute paths
    try:
        abs_list = [p.resolve() for p in paths if p is not None]
    except Exception:
        abs_list = [Path(str(p)) for p in paths if p is not None]

    if not abs_list:
        return None

    try:
        common = Path(os.path.commonpath([str(p) for p in abs_list]))
        # If common is a file path (happens rarely), use its parent
        if common.is_file():
            common = common.parent
        return common
    except Exception:
        return None


def main():
    parser = argparse.ArgumentParser(description="Convert CSV-listed videos to 16fps under a custom root and update vid_path.")
    parser.add_argument("--input-csv", default="/mnt/cfs/shanhai/lihaoran/Data_process/pipeline_for_openhuman/tmp/filter_halfbody/ray_log/0922_5000.csv", help="Path to input CSV with a 'vid_path' column.")
    parser.add_argument("--output-csv", default="/mnt/cfs/shanhai/lihaoran/Data_process/pipeline_for_openhuman/tmp/filter_halfbody/ray_log/0922_5000_fps16.csv", help="Path to output CSV.")
    parser.add_argument("--out-root", default="/mnt/cfs/shanhai/Datasets/16fps_5000sample", help="Root directory to place converted videos under (not next to originals).")
    parser.add_argument("--rel-base", default=None, help="Optional base directory to preserve relative structure from.")
    parser.add_argument("--fps", type=int, default=16, help="Target frames per second (default: 16).")
    parser.add_argument("--workers", type=int, default=16, help="Parallel workers (ffmpeg processes).")
    parser.add_argument("--suffix", type=str, default="_fps16", help="Suffix added before extension for outputs.")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing converted files.")
    parser.add_argument("--no-audio-copy", action="store_true", help="Do not copy audio stream; re-encode instead.")
    args = parser.parse_args()

    if not has_ffmpeg():
        print("ERROR: ffmpeg not found in PATH. Please install ffmpeg first.", file=sys.stderr)
        sys.exit(2)

    input_csv = Path(args.input_csv)
    output_csv = Path(args.output_csv)
    out_root = Path(args.out_root)

    if not input_csv.exists():
        print(f"ERROR: input CSV not found: {input_csv}", file=sys.stderr)
        sys.exit(2)

    try:
        df = pd.read_csv(input_csv, encoding="utf-8-sig")
    except UnicodeDecodeError:
        df = pd.read_csv(input_csv, encoding="utf-8", errors="ignore")

    if "vid_path" not in df.columns:
        print("ERROR: 'vid_path' column not found in CSV.", file=sys.stderr)
        sys.exit(2)

    out_root.mkdir(parents=True, exist_ok=True)

    # Gather all input paths
    in_paths: List[Optional[Path]] = []
    for vp in df["vid_path"].tolist():
        if isinstance(vp, str) and vp.strip():
            in_paths.append(Path(vp).expanduser())
        else:
            in_paths.append(None)

    # Determine rel_base: prefer user-provided; otherwise auto-detect across valid paths
    rel_base: Optional[Path] = Path(args.rel_base).resolve() if args.rel_base else None
    if rel_base is None:
        valid_paths = [p for p in in_paths if p is not None]
        rel_base = auto_detect_rel_base(valid_paths)
        if rel_base is not None:
            print(f"[INFO] Auto-detected rel-base: {rel_base}")
        else:
            print("[WARN] Could not auto-detect a common base; files will be placed flat under out-root (risk of name collisions).")

    # Prepare conversion tasks
    tasks = []
    for rec_idx, vp in enumerate(df["vid_path"].tolist()):
        if not isinstance(vp, str) or not vp.strip():
            tasks.append((rec_idx, None, None))
            continue
        in_path = Path(vp).expanduser()
        out_path = build_output_path_under_root(in_path, out_root, suffix=args.suffix, rel_base=rel_base)
        tasks.append((rec_idx, in_path, out_path))

    # Worker function
    from concurrent.futures import ThreadPoolExecutor, as_completed

    def process_one(in_path: Optional[Path], out_path: Optional[Path]):
        if in_path is None or out_path is None:
            return False, None, None, "Empty vid_path"
        if out_path.exists() and not args.overwrite:
            return True, in_path, out_path, None

        ok, err = run_ffmpeg_convert(
            in_path=in_path,
            out_path=out_path,
            fps=args.fps,
            video_codec="libx264",
            crf=18,
            preset="veryfast",
            keep_audio_copy=not args.no_audio_copy,
            overwrite=True,
        )
        return ok, in_path, out_path, err

    total = len(tasks)
    successes = 0
    failures = 0

    print(f"Starting conversion of {total} videos to {args.fps}fps under {out_root} with {max(args.workers,1)} workers...")

    with ThreadPoolExecutor(max_workers=max(args.workers, 1)) as ex:
        future_to_idx = {ex.submit(process_one, t[1], t[2]): t[0] for t in tasks}
        for fut in as_completed(future_to_idx):
            rec_idx = future_to_idx[fut]
            _, in_path, out_path = tasks[rec_idx]
            try:
                ok, ip, op, err = fut.result()
            except Exception as e:
                ok, ip, op, err = False, in_path, out_path, str(e)

            if ok and op is not None:
                df.at[rec_idx, "vid_path"] = str(op)
                successes += 1
                print(f"[OK] {ip} -> {op}")
            else:
                failures += 1
                if ip is None:
                    print(f"[SKIP] Row {rec_idx}: empty vid_path")
                else:
                    print(f"[FAIL] {ip} -> {op} :: {err}")

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_csv, index=False, encoding="utf-8-sig")

    print(f"\nDone. Success: {successes}, Failures/Skipped: {failures}.")
    print(f"Output CSV written to: {output_csv}")


if __name__ == "__main__":
    main()

