#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import re
import os, sys, json, csv, argparse
from typing import Iterable, Dict, Any, List, Set, Tuple

Scalar = (str, int, float, bool, type(None))

def is_scalar(x: Any) -> bool:
    return isinstance(x, Scalar)

def coerce_value(v: Any) -> Any:
    """将非标量安全转成字符串（JSON），标量保持原样"""
    if is_scalar(v):
        return v
    try:
        return json.dumps(v, ensure_ascii=False)
    except Exception:
        return str(v)

def iter_files(path: str, exts: Tuple[str, ...]) -> Iterable[str]:
    """递归收集符合后缀的文件"""
    if os.path.isdir(path):
        for root, _, files in os.walk(path, followlinks=False):
            for f in files:
                if f.lower().endswith(exts):
                    yield os.path.join(root, f)
    else:
        if path.lower().endswith(exts):
            yield path

def _read_text(fp: str) -> str:
    # 统一二进制读，逐个编码尝试
    with open(fp, "rb") as f:
        raw = f.read()
    for enc in ("utf-8", "utf-8-sig", "gb18030", "latin-1"):
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", errors="replace")

def _maybe_strip_jsonc(s: str) -> str:
    # 剥离 JSONC 风格注释（可选）
    s = re.sub(r"/\*.*?\*/", "", s, flags=re.S)      # 块注释
    s = re.sub(r"^\s*//.*?$", "", s, flags=re.M)     # 行注释
    return s

def iter_records_from_file(fp: str):
    """从 .json / .jsonl 读取记录（容错编码 & 可选剥离注释）"""
    lower = fp.lower()
    try:
        text = _read_text(fp)
        text = _maybe_strip_jsonc(text)
        if lower.endswith(".jsonl"):
            for line in text.splitlines():
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except Exception:
                    obj = json.loads(_maybe_strip_jsonc(line))
                if isinstance(obj, dict):
                    yield obj
                elif isinstance(obj, list):
                    for it in obj:
                        if isinstance(it, dict):
                            yield it
        else:  # .json
            try:
                obj = json.loads(text)
            except Exception:
                obj = json.loads(_maybe_strip_jsonc(text))
            if isinstance(obj, dict):
                yield obj
            elif isinstance(obj, list):
                for it in obj:
                    if isinstance(it, dict):
                        yield it
    except Exception as e:
        print(f"[WARN] skip file due to error: {fp}: {e}", file=sys.stderr)

def collect_headers_for_file(fp: str, exclude: Set[str]) -> List[str]:
    keys: Set[str] = set()
    for rec in iter_records_from_file(fp):
        for k in rec.keys():
            if k not in exclude:
                keys.add(k)
    return sorted(keys)

def ensure_parent_dir(path: str):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)

def make_out_path_for_file(in_file: str, out_dir: str, base_dir: str | None) -> str:
    """生成输出 csv 路径：
       - 若 base_dir 不为空：在 out_dir 下保留与 base_dir 的相对目录结构
       - 否则：直接放到 out_dir 下，用输入文件的 basename 改后缀为 .csv
    """
    if base_dir and os.path.isdir(base_dir):
        rel = os.path.relpath(in_file, start=base_dir)
        rel_no_ext = os.path.splitext(rel)[0]
        out_fp = os.path.join(out_dir, rel_no_ext + ".csv")
    else:
        out_fp = os.path.join(out_dir, os.path.splitext(os.path.basename(in_file))[0] + ".csv")
    return out_fp

def write_csv_for_file(in_file: str, out_dir: str, exclude: Set[str]):
    headers = collect_headers_for_file(in_file, exclude)
    if not headers:
        print(f"[INFO] no headers found in {in_file}, skip.")
        return

    # 确定 base_dir：如果用户传的是目录，就保留目录结构；如果是文件，就不保留
    base_dir = None
    # 在主调函数里会传进来，这里兼容：从 env 取一个标志也行，但更简洁是在调用处传参
    # 这里简单处理：如果用户的 inputs 只有一个目录，则 relpath；多输入时在调用处处理。

    # 默认不保留层级；由上层 process_path 负责传 base_dir
    out_fp = make_out_path_for_file(in_file, out_dir, base_dir)
    ensure_parent_dir(out_fp)

    total = 0
    with open(out_fp, "w", encoding="utf-8", newline="") as fo:
        writer = csv.DictWriter(fo, fieldnames=headers)
        writer.writeheader()
        for rec in iter_records_from_file(in_file):
            row = {}
            for k in headers:
                if k in rec and k not in exclude:
                    row[k] = coerce_value(rec[k])
                else:
                    row[k] = None
            writer.writerow(row)
            total += 1
    print(f"[OK] {in_file} -> {out_fp} ({total} rows, {len(headers)} cols)")

def process_path(path: str, out_dir: str, exclude: Set[str], exts: Tuple[str, ...], keep_structure: bool):
    """处理单个输入路径：如果是目录，遍历子文件；如果是文件，直接转换"""
    if os.path.isdir(path):
        for fp in iter_files(path, exts):
            # 保留目录结构
            base_dir = path if keep_structure else None
            out_fp = make_out_path_for_file(fp, out_dir, base_dir)
            ensure_parent_dir(out_fp)

            headers = collect_headers_for_file(fp, exclude)
            if not headers:
                print(f"[INFO] no headers found in {fp}, skip.")
                continue

            total = 0
            with open(out_fp, "w", encoding="utf-8", newline="") as fo:
                writer = csv.DictWriter(fo, fieldnames=headers)
                writer.writeheader()
                for rec in iter_records_from_file(fp):
                    row = {k: (coerce_value(rec[k]) if (k in rec and k not in exclude) else None)
                           for k in headers}
                    writer.writerow(row)
                    total += 1
            print(f"[OK] {fp} -> {out_fp} ({total} rows, {len(headers)} cols)")
    else:
        write_csv_for_file(path, out_dir, exclude)

def main():
    ap = argparse.ArgumentParser(description="Convert JSON/JSONL to per-file CSV (exclude specific keys).")
    ap.add_argument("inputs", nargs="+",
                    help="Input file(s) or directory(ies)")
    ap.add_argument("-o", "--out", required=False, default="./json2csv_out",
                    help="Output directory (each input produces its own CSV here)")
    ap.add_argument("--exclude",nargs="*", default=["box_valid", "box_path","bitrate_kbps","bitrate_kbps_per_frame","bitrate_kbps_pixel","file_size"],)
    ap.add_argument("--exts", nargs="*", default=[".json", ".jsonl"],
                    help="File extensions to include")
    ap.add_argument("--nostructure", action="store_true",
                    help="Do NOT preserve input directory structure under output dir")
    args = ap.parse_args()

    out_dir = args.out
    os.makedirs(out_dir, exist_ok=True)

    exclude = set(args.exclude)
    exts = tuple(s.lower() if s.startswith(".") else "." + s.lower() for s in args.exts)
    keep_structure = not args.nostructure if hasattr(args, "nostructure") else True  # 兼容性

    # 逐个输入处理
    for p in args.inputs:
        process_path(p, out_dir, exclude, exts, keep_structure)

if __name__ == "__main__":
    main()
