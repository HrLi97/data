import csv
import json
import os
import argparse
from pathlib import Path
import subprocess
from typing import Optional, Dict, Any
from urllib.parse import urlparse, unquote
import hashlib
import shutil
import mimetypes
import pandas as pd
import numpy as np
import ray
from datetime import datetime, date
from pathlib import Path as _Path

def _csv_safe_scalar(v):
    if v is None or isinstance(v, (str, int, float, bool)):
        return v
    if isinstance(v, (np.integer, np.floating, np.bool_)):
        return v.item()
    if isinstance(v, (datetime, date)):
        return v.isoformat()
    if isinstance(v, _Path):
        return str(v)
    if isinstance(v, (list, tuple, set)):
        try:
            return json.dumps(list(v), ensure_ascii=False)
        except Exception:
            return str(v)
    if isinstance(v, dict):
        try:
            return json.dumps(v, ensure_ascii=False)
        except Exception:
            return str(v)
    return str(v)

def _csv_sanitize_row(row: Dict[str, Any]) -> Dict[str, Any]:
    return {k: _csv_safe_scalar(v) for k, v in row.items()}



def _parse_fraction_to_float(s: str) -> Optional[float]:
    s = (s or "").strip()
    try:
        if "/" in s:
            num, den = s.split("/", 1)
            num = float(num); den = float(den)
            if den != 0:
                return num / den
        elif s:
            return float(s)
    except Exception:
        return None
    return None


def _parse_ffprobe_rate(rate: str) -> Optional[float]:
    """把 '25/1'、'30000/1001'、'25'、'0/0'、'N/A' 转为 float 或 None。"""
    if not rate or rate in ("0/0", "N/A"):
        return None
    rate = rate.strip()
    try:
        if "/" in rate:
            n, d = rate.split("/", 1)
            n = float(n); d = float(d)
            return (n / d) if d != 0 else None
        return float(rate)
    except Exception:
        return None


def probe_fps(path: str) -> Optional[float]:
    """尽量稳妥地探测视频帧率。"""
    # 检查ffprobe是否存在
    if not shutil.which("ffprobe"):
        raise RuntimeError("ffprobe not found in PATH")

    # 检查文件存在性和可读性
    if not os.path.exists(path):
        raise FileNotFoundError(f"Video file not found: {path}")

    # # 检查是否为视频文件
    # mime_type = mimetypes.guess_type(path)[0]
    # if not mime_type or not mime_type.startswith('video/'):
    #     raise ValueError(f"Not a video file: {path}")

    # 方案 1：JSON 全流
    cmd1 = ["ffprobe", "-v", "error", "-print_format", "json", "-show_streams", path]
    p1 = subprocess.run(cmd1, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    if p1.returncode == 0 and p1.stdout.strip():
        try:
            data = json.loads(p1.stdout)
            streams = [s for s in data.get("streams", []) if s.get("codec_type") == "video"]
            if streams:
                default_stream = None
                for s in streams:
                    disp = s.get("disposition") or {}
                    if disp.get("default") == 1:
                        default_stream = s
                        break
                st = default_stream or streams[0]
                fps = (_parse_ffprobe_rate(st.get("avg_frame_rate"))
                       or _parse_ffprobe_rate(st.get("r_frame_rate")))
                if fps and fps > 0:
                    return fps
        except Exception:
            pass

    # 方案 2：单值输出
    for key in ("avg_frame_rate", "r_frame_rate"):
        cmd2 = [
            "ffprobe", "-v", "error",
            "-select_streams", "v:0",
            "-show_entries", f"stream={key}",
            "-of", "default=nokey=1:noprint_wrappers=1",
            path,
        ]
        p2 = subprocess.run(cmd2, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        fps = _parse_ffprobe_rate(p2.stdout.strip())
        if fps and fps > 0:
            return fps

    # 方案 3：放宽分析窗口
    cmd3 = [
        "ffprobe", "-v", "error",
        "-print_format", "json", "-show_streams",
        "-analyzeduration", "2147483647", "-probesize", "2147483647",
        path,
    ]
    p3 = subprocess.run(cmd3, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    if p3.returncode == 0 and p3.stdout.strip():
        try:
            data = json.loads(p3.stdout)
            streams = [s for s in data.get("streams", []) if s.get("codec_type") == "video"]
            if streams:
                st = streams[0]
                fps = (_parse_ffprobe_rate(st.get("avg_frame_rate"))
                       or _parse_ffprobe_rate(st.get("r_frame_rate")))
                if fps and fps > 0:
                    return fps
        except Exception:
            pass

    return None


def _get_local_path(item: Dict[str, Any]) -> Optional[str]:
    cand = item.get('path')
    if isinstance(cand, (list, tuple)):
        cand = cand[0]
    if not cand:
        return None

    p = urlparse(str(cand))
    if p.scheme in ("http", "https"):
        return str(cand)
    if p.scheme == "file":
        return unquote(p.path)
    return str(cand)


def _mk_out_path(src_root: str, out_root: str, src_path: str, fps_required: float) -> Path:
    """
    保留源路径的相对结构，生成对应的输出路径。
    """
    src_root = Path(src_root).resolve()
    out_root = Path(out_root)
    src_path = Path(src_path).resolve()

    # 计算 src_path 相对于 src_root 的相对路径
    try:
        rel_path = src_path.relative_to(src_root)
    except ValueError as e:
        raise ValueError(f"src_path {src_path} is not under src_root {src_root}") from e

    # 构造输出路径：保留目录结构，文件名加后缀
    out_dir = out_root / rel_path.parent
    out_dir.mkdir(parents=True, exist_ok=True)

    # 原始文件名（无扩展名，因为你的文件没扩展名）
    stem = rel_path.stem if rel_path.suffix else rel_path.name
    fps_int = int(round(fps_required))
    out_name = f"{stem}__fps{fps_int}.mp4"

    return out_dir / out_name


def process_to_dir(
    input_path: str,
    out_root: str,
    src_root: str,
    fps_required: float = 25.0,
    fps_tol: float = 0.05,
    overwrite: bool = False,
    copy_if_same_fps: bool = True,
) -> Dict[str, Any]:
    """
    不替换源文件；在 out_root 中生成结果并返回信息字典：
      {
        "out_path": <str>,
        "measured_fps": <float|None>,
        "transcode": <bool>,   # True 表示发生了重编码,False 仅容器/流复制
      }
    """
    purl = urlparse(input_path)

    if not os.path.exists(input_path):
        raise FileNotFoundError(f"file_not_found: {input_path}")

    out_path = _mk_out_path(src_root, out_root, input_path, fps_required)
    out_tmp = str(out_path) + ".part"

    # 检查磁盘空间
    try:
        out_dir = Path(out_path).parent
        free_space = shutil.disk_usage(out_dir).free
        input_size = os.path.getsize(input_path)
        if free_space < input_size * 2:  # 预留2倍空间
            raise OSError(f"Insufficient disk space for processing {input_path}")
    except OSError:
        pass  # 如果无法获取磁盘空间，继续处理

    # 目标已存在且不覆盖则直接返回
    if os.path.exists(out_path) and not overwrite:
        fps_measured = probe_fps(out_path)  # 可选
        return {"out_path": str(out_path), "measured_fps": fps_measured, "transcode": False}

    # 清理旧的 .part
    if os.path.exists(out_tmp):
        try:
            os.remove(out_tmp)
        except Exception:
            pass

    fps = probe_fps(input_path)
    need_transcode = not (fps is not None and abs(fps - fps_required) <= fps_tol)

    common_flags = ["-y", "-nostdin", "-hide_banner", "-loglevel", "error"]

    try:
        if need_transcode:
            # 重编码到 CFR=25 H.264；音频尽量 copy，不行再回退 AAC
            base_cmd = [
                "ffmpeg", *common_flags,
                "-i", input_path,
                "-vf", f"fps={int(fps_required)}",
                "-vsync", "cfr",
                "-f", "mp4",
                "-c:v", "libx264",
                "-preset", "veryfast",
                "-crf", "10",
                "-c:a", "copy",
                "-movflags", "+faststart",
                out_tmp,
            ]
            try:
                subprocess.run(base_cmd, check=True)
            except subprocess.CalledProcessError:
                fallback_cmd = [
                    "ffmpeg", *common_flags,
                    "-i", input_path,
                    "-vf", f"fps={int(fps_required)}",
                    "-vsync", "cfr",
                    "-f", "mp4",
                    "-c:v", "libx264",
                    "-preset", "veryfast",
                    "-crf", "10",
                    "-c:a", "aac", "-b:a", "160k",
                    "-movflags", "+faststart",
                    out_tmp,
                ]
                subprocess.run(fallback_cmd, check=True)
        else:
            if copy_if_same_fps:
                copy_cmd = [
                    "ffmpeg", *common_flags,
                    "-i", input_path,
                    "-f", "mp4",
                    "-c", "copy",
                    "-movflags", "+faststart",
                    out_tmp,
                ]
                try:
                    subprocess.run(copy_cmd, check=True)
                except subprocess.CalledProcessError:
                    # 不兼容则回退重编码（最稳）
                    reencode_cmd = [
                        "ffmpeg", *common_flags,
                        "-i", input_path,
                        "-f", "mp4",
                        "-c:v", "libx264",
                        "-preset", "veryfast",
                        "-crf", "10",
                        "-c:a", "aac", "-b:a", "160k",
                        "-movflags", "+faststart",
                        out_tmp,
                    ]
                    subprocess.run(reencode_cmd, check=True)
                    need_transcode = True
            else:
                # 强制重编码（很少需要）
                force_cmd = [
                    "ffmpeg", *common_flags,
                    "-i", input_path,
                    "-vf", f"fps={int(fps_required)}",
                    "-vsync", "cfr",
                    "-f", "mp4",
                    "-c:v", "libx264",
                    "-preset", "veryfast",
                    "-crf", "10",
                    "-c:a", "aac", "-b:a", "160k",
                    "-movflags", "+faststart",
                    out_tmp,
                ]
                subprocess.run(force_cmd, check=True)
                need_transcode = True

        os.replace(out_tmp, out_path)

        return {"out_path": str(out_path), "measured_fps": fps, "transcode": need_transcode}

    finally:
        if os.path.exists(out_tmp):
            try:
                os.remove(out_tmp)
            except Exception:
                pass

def validate_args(args):
    """验证命令行参数"""
    if args.fps_required <= 0:
        raise ValueError("fps_required must be positive")
    if args.fps_tol < 0:
        raise ValueError("fps_tol must be non-negative")
    if not os.path.exists(args.csv_file):
        raise FileNotFoundError(f"CSV file not found: {args.csv_file}")
    
    os.makedirs(args.out_root, exist_ok=True)
    if not os.access(args.out_root, os.W_OK):
        raise PermissionError(f"No write permission for output directory: {args.out_root}")
    
    os.makedirs(args.ray_log, exist_ok=True)
    if not os.access(args.ray_log, os.W_OK):
        raise PermissionError(f"No write permission for log directory: {args.ray_log}")

def clean_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """清理DataFrame中的NaN值"""
    df_clean = df.replace({np.nan: None})
    return df_clean

# ---------- CLI & Ray ----------
parser = argparse.ArgumentParser()
parser.add_argument('--is_local', action='store_true')
parser.add_argument('--fps_required', type=float, default=25.0)
parser.add_argument('--fps_tol', type=float, default=0.05)

parser.add_argument('--ray_log', default="/mnt/cfs/shanhai/lihaoran/Data_process/pipeline_for_openhuman/tmp/fps/0919_openhuman_one_human_all_25fps/")
parser.add_argument('--csv_file', default="/mnt/cfs/shanhai/lihaoran/data/OpenHumanVid-final/part_003/")
parser.add_argument('--out_root', default="/mnt/cfs/shanhai/lihaoran/data/OpenHumanVid-final/25fps_part/part_003/")
parser.add_argument('--overwrite', action='store_true')
parser.add_argument('--no_copy_if_same', action='store_true', help="同帧率也强制重编码")
parser.add_argument('--src_root', default="/mnt/cfs/shanhai/lihaoran/data/OpenHumanVid-final/", help="源文件根目录")
args = parser.parse_args()


class Worker:
    def __init__(self):
        pass

    def __call__(self, item: Dict[str, Any]):
        result = dict(item)

        result.setdefault('proc_status', 0)            # 0/1
        result.setdefault('proc_path_fps25', None)     # 输出路径
        result.setdefault('proc_transcode', 0)         # 0/1
        result.setdefault('proc_measured_fps', None)   # float or None
        result.setdefault('proc_error', None)          # str or None

        path = _get_local_path(result)
        if not path:
            result['proc_error'] = 'no_path_field_found'
            return result

        try:
            if urlparse(path).scheme in ("http", "https"):
                raise RuntimeError("input_is_remote_http_https_cannot_replace_in_place")

            info = process_to_dir(
                path,
                out_root=args.out_root,
                src_root=args.src_root,
                fps_required=args.fps_required,
                fps_tol=args.fps_tol,
                overwrite=args.overwrite,
                copy_if_same_fps=not args.no_copy_if_same,
            )

            result['proc_status'] = 1
            result['proc_path_fps25'] = info['out_path']
            result['proc_measured_fps'] = info.get('measured_fps')
            result['proc_transcode'] = int(bool(info.get('transcode', False)))

        except Exception as e:
            result['proc_error'] = str(e)

        return result

if __name__ == "__main__":
    # 验证参数
    validate_args(args)
    
    if args.is_local:
        samples = list(csv.DictReader(open(args.csv_file, "r", encoding="utf-8-sig")))
        worker = Worker()
        for item in samples:
            out = worker(item)
            if out.get('status') == 1:
                print(out.get('loca_path_a100_fps25'))
            else:
                print("ERROR:", out.get('error'), "| src:", _get_local_path(item))
    else:
        # 读取CSV并清理数据
        print("Reading and cleaning CSV file...")
        df = pd.read_csv(args.csv_file, encoding="utf-8-sig", engine="python")
        
        # 清理数据
        df_clean = clean_dataframe(df)
        print(f"Original shape: {df.shape}, Cleaned shape: {df_clean.shape}")
        
        print(df_clean)

        # 创建Ray数据集
        ds = ray.data.from_pandas(df_clean).repartition(64)

        predictions = ds.map(
            Worker,
            num_cpus=1,
            concurrency=64,
        )
        predictions = predictions.map(_csv_sanitize_row)
        
        # 输出结果
        output_file = os.path.join(args.ray_log, "fps_processed.csv")
        predictions.write_csv(output_file)
        print(f"Results saved to: {output_file}")