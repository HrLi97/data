#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse, csv, os, subprocess, shlex, math, sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from functools import partial
from typing import Optional, Tuple
from tqdm import tqdm

def parse_args():
    p = argparse.ArgumentParser("Filter rows whose video fps == 25 (within tolerance).")
    p.add_argument("--input_csv", default="/mnt/cfs/shanhai/lihaoran/Data_process/pipeline_for_openhuman/tmp/inference_ray/merge_0912.csv")
    p.add_argument("--output_csv", default="/mnt/cfs/shanhai/lihaoran/Data_process/pipeline_for_openhuman/tmp/inference_ray/merge_0912_25fps.csv")
    p.add_argument("--path_column", default="loca_path_a100", help="若不给则自动从 video_path/loca_path_a100/path/video 中探测")
    p.add_argument("--workers", type=int, default=64)
    p.add_argument("--target_fps", type=float, default=25.0)
    p.add_argument("--tolerance", type=float, default=0.05)  # 允许轻微误差
    p.add_argument("--log_path", default="", help="可选：记录失败或缺失的视频路径")
    return p.parse_args()

# ---------- FPS 获取：优先 ffprobe，失败回退到 OpenCV ----------

def _parse_fraction(txt: str) -> Optional[float]:
    if not txt or txt.strip().upper() in {"N/A", "0/0"}:
        return None
    s = txt.strip()
    if "/" in s:
        a, b = s.split("/", 1)
        try:
            a = float(a); b = float(b)
            if b == 0: return None
            return a / b
        except Exception:
            return None
    try:
        return float(s)
    except Exception:
        return None

def fps_via_ffprobe(path: str) -> Optional[float]:
    # 取 avg_frame_rate，失败再取 r_frame_rate
    for key in ("avg_frame_rate", "r_frame_rate"):
        cmd = f'ffprobe -v error -select_streams v:0 -show_entries stream={key} -of default=nokey=1:noprint_wrappers=1 {shlex.quote(path)}'
        try:
            out = subprocess.check_output(cmd, shell=True, stderr=subprocess.STDOUT, timeout=10)
            fps = _parse_fraction(out.decode().strip().splitlines()[-1] if out else "")
            if fps and fps > 0:
                return fps
        except Exception:
            continue
    return None

def fps_via_opencv(path: str) -> Optional[float]:
    try:
        import cv2
    except Exception:
        return None
    try:
        cap = cv2.VideoCapture(path)
        if not cap.isOpened():
            cap.release()
            return None
        fps = cap.get(cv2.CAP_PROP_FPS)
        cap.release()
        if fps and fps > 0 and math.isfinite(fps):
            return float(fps)
        return None
    except Exception:
        return None

def get_fps(path: str) -> Optional[float]:
    # 先 ffprobe，后 OpenCV
    fps = fps_via_ffprobe(path)
    if fps is None:
        fps = fps_via_opencv(path)
    return fps

# ---------- CSV 处理 ----------

CANDIDATE_PATH_KEYS = ("video_path", "loca_path_a100", "path", "video")
def pick_path(row: dict, prefer_key: str = "") -> Optional[str]:
    if prefer_key and prefer_key in row and str(row[prefer_key]).strip():
        return str(row[prefer_key]).strip()
    for k in CANDIDATE_PATH_KEYS:
        v = row.get(k)
        if v is None: 
            continue
        # 兼容 list 标量
        if isinstance(v, (list, tuple)):
            v = v[0] if v else ""
        v = str(v).strip()
        if v:
            return v
    return None

def check_row(row: dict, path_key: str, target_fps: float, tol: float) -> Tuple[bool, Optional[str], Optional[float], Optional[str]]:
    """
    返回: (保留?, 路径, fps, 错误信息)
    """
    path = pick_path(row, path_key)
    if not path:
        return (False, None, None, "missing_path")
    fps = get_fps(path)
    if fps is None:
        return (False, path, None, "probe_failed")
    keep = abs(fps - target_fps) <= tol
    return (keep, path, fps, None if keep else f"fps={fps:.6f}")

# def main():
#     args = parse_args()
#     os.makedirs(os.path.dirname(args.output_csv), exist_ok=True)
#     log_f = open(args.log_path, "w", encoding="utf-8") if args.log_path else None

#     # 读入 CSV（流式）
#     with open(args.input_csv, "r", encoding="utf-8-sig", newline="") as fin, \
#          open(args.output_csv, "w", encoding="utf-8-sig", newline="") as fout:

#         reader = csv.DictReader(fin)
#         fieldnames = reader.fieldnames or []
#         writer = csv.DictWriter(fout, fieldnames=fieldnames)
#         writer.writeheader()

#         # 并发提交任务
#         executor = ThreadPoolExecutor(max_workers=args.workers)
#         futures = []
#         total = 0
#         for row in reader:
#             total += 1
#             futures.append(executor.submit(check_row, row, args.path_column, args.target_fps, args.tolerance))

#         kept = 0
#         dropped = 0

#         for fut in tqdm(as_completed(futures), total=len(futures), ncols=100, desc="filter-25fps"):
#             keep, path, fps, err = fut.result()
#             # 这里无法从 future 拿到原 row；为保证一致，我们把 row 也放进 future 参数
#             # 简单修：把 row 随 task 一起传过去
#         # ---- 修正：重新实现带 row 的提交 ----

def main():
    args = parse_args()
    os.makedirs(os.path.dirname(args.output_csv), exist_ok=True)
    log_f = open(args.log_path, "w", encoding="utf-8") if args.log_path else None

    def task(row):
        ok, path, fps, err = check_row(row, args.path_column, args.target_fps, args.tolerance)
        return (ok, row, path, fps, err)

    with open(args.input_csv, "r", encoding="utf-8-sig", newline="") as fin, \
         open(args.output_csv, "w", encoding="utf-8-sig", newline="") as fout:

        reader = csv.DictReader(fin)
        fieldnames = reader.fieldnames or []
        writer = csv.DictWriter(fout, fieldnames=fieldnames)
        writer.writeheader()

        # 提交
        rows = list(reader)  # 若数据非常大，可改为分块读取，这里为简洁直接载入
        kept = dropped = 0
        with ThreadPoolExecutor(max_workers=args.workers) as ex:
            for ok, row, path, fps, err in tqdm(ex.map(task, rows), total=len(rows), ncols=100, desc="filter-25fps"):
                if ok:
                    writer.writerow(row)
                    kept += 1
                else:
                    dropped += 1
                    if log_f:
                        log_f.write(f"{path or '<no-path>'}\t{err or 'not_25fps'}\n")

        print(f"[DONE] total={len(rows)}, kept={kept}, dropped={dropped}, out={args.output_csv}")
    if log_f:
        log_f.close()

if __name__ == "__main__":
    main()
