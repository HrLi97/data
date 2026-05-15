# -*- coding: utf-8 -*-
"""
分离 GPU 推理 与 CPU 可视化 的 WholeBody 姿态估计流水线
- 关键点不落盘，GPU->CPU 通过内存传递（kp_records）
- 多 CSV 输入（单CSV / 逗号分隔 / 目录*.csv / 清单文件每行一个CSV）
- 全流程保留原始 CSV 的所有列；输出新增列：is_valid, is_fullbody, video_name, fps, H, W
- 统一使用 pandas batch；避免 "row 是列名" 的问题
"""

import argparse
import os
import sys
sys.path.append('/mnt/cfs/shanhai/zhouyang/DataProcess')
import os.path as path
import glob
import mmcv
import ffmpeg
from local_rtmlib import Wholebody, draw_skeleton, PoseTracker
# from body_detect import is_fullbody_strict
import numpy as np
import ray
import pandas as pd
import torch
from dataclasses import dataclass
from typing import Dict, Tuple, Optional

# ======================== 阈值（可调） ========================
KPT_SCORE_THR = 0.30
FULL_MIN_VISIBLE = 26
BOTTOM_REGION_RATIO = 0.70
BOTTOM_MIN_COUNT = 4
FULL_FRAME_RATIO = 0.50     # 视频级全身帧占比阈值

# ======================== 参数 ========================
parser = argparse.ArgumentParser(description='分离GPU推理与CPU可视化（内存关键点，多CSV，保留原始列）')
parser.add_argument("--save_path", default="/mnt/cfs/shanhai/lihaoran/Data_process/pipeline_for_openhuman/tmp/filter_halfbody/0922_all/vis/",
                    help="可视化输出目录")
parser.add_argument('--csv_path', default="/mnt/cfs/shanhai/Datasets/csv/all.csv",
                    help="单CSV/逗号分隔CSV/目录/清单文件（每行一个CSV路径）")
parser.add_argument('--write_csv_dir', default="/mnt/cfs/shanhai/lihaoran/Data_process/pipeline_for_openhuman/tmp/filter_halfbody/ray_log/0922/",
                    help="输出CSV目录（多分片）")
parser.add_argument('--frame_stride', type=int, default=10,
                    help='抽帧间隔（例如 10 表示每隔 10 帧取 1 帧）')
parser.add_argument('--full_frame_ratio', type=float, default=0.5,
                    help='视频级全身通过阈值，0.5=至少一半抽样帧为全身')
parser.add_argument('--gpu_concurrency', type=int, default=8, help="GPU 并发 worker 数")
parser.add_argument('--cpu_concurrency', type=int, default=30, help="CPU 可视化并发 worker 数")
parser.add_argument('--batch_size', type=int, default=1, help="batch size（建议1：逐视频处理）")
parser.add_argument('--vis', default=True,
                    help='开启CPU可视化并在内存保留kp_records；默认关闭不做可视化也不保留大对象')

opt = parser.parse_args()

from dataclasses import dataclass
from typing import Dict, Tuple, Optional

# @dataclass
# class FullBodyConfig:
#     kpt_score_thr: float = 0.4
#     min_total_visible_abs: Optional[int] = 40
#     min_total_visible_ratio: float = 0.6 # 133→32；25→6；18→4~5
#     # 下半身可见点阈值（占该骨架“下半身点数”的比例）
#     min_lower_visible_ratio: float = 0.6   # 12→>=7/8；6→>=4
#     require_both_legs: bool = True

@dataclass
class FullBodyConfig:
    # 全局阈值
    kpt_score_thr: float = 0.5
    kpt_score_thr_lower: float = 0.5
    min_total_visible_abs: Optional[int] = None
    min_total_visible_ratio: float = 0.45
    min_lower_visible_ratio: float = 0.5
    require_both_legs: bool = True

    # ===== 腰部放行（新增）=====
    allow_waist_only: bool = True
    waist_visible_ratio: float = 0.50

def strict_fullbody_config() -> FullBodyConfig:
    return FullBodyConfig()

# --------- 基础工具 ---------
def _safe_vis_mask(scores: np.ndarray, thr: float) -> np.ndarray:
    sc = np.asarray(scores)
    if sc.ndim == 3 and sc.shape[0] == 1: sc = sc[0, :, :]
    if sc.ndim == 2 and sc.shape[0] == 1: sc = sc[0, :]
    if sc.ndim == 2: sc = sc.max(axis=1)
    return sc.reshape(-1) >= thr

def _xy_array(keypoints: np.ndarray) -> np.ndarray:
    kp = np.asarray(keypoints)
    if kp.ndim == 3 and kp.shape[0] == 1: kp = kp[0]
    return kp

# def _ok(idx: int, vis: np.ndarray, K: int) -> bool:
#     return (0 <= idx < K) and bool(vis[idx])

def _ok(i, vis, K) -> bool:
    if i is None:
        return False
    try:
        ii = int(i)
    except Exception:
        return False
    if ii < 0 or ii >= K:
        return False
    try:
        return bool(vis[ii])
    except Exception:
        return False


# --------- 各骨架候选配置 ---------
def _profiles_wholebody_133_and_shift():
    prof133 = {
        "type": "wholebody133",
        "idx": dict(
            L_SHOULDER=5,  R_SHOULDER=6,
            L_HIP=11, R_HIP=12, L_KNEE=13, R_KNEE=14, L_ANK=15, R_ANK=16,
            L_BIG=17, L_SML=18, L_HEEL=19, R_BIG=20, R_SML=21, R_HEEL=22,
            MID_HIP=None
        ),
        # ★ 下半身点集：把 MID_HIP 也纳入（若为 None 会自动忽略）
        "lower_body_idxs": [11,13,15, 12,14,16, 17,18,19, 20,21,22],  # MID_HIP 会在运行时动态加入
        "has_feet": True
    }
    prof134_shift = {
        "type": "wholebody134_shift",
        "idx": dict(
            L_SHOULDER=6,  R_SHOULDER=7,
            L_HIP=12, R_HIP=13, L_KNEE=14, R_KNEE=15, L_ANK=16, R_ANK=17,
            L_BIG=18, L_SML=19, L_HEEL=20, R_BIG=21, R_SML=22, R_HEEL=23,
            MID_HIP=None
        ),
        "lower_body_idxs": [12,14,16, 13,15,17, 18,19,20, 21,22,23],
        "has_feet": True
    }
    return [prof133, prof134_shift]

def _profile_openpose25():
    return {
        "type": "openpose25",
        "idx": dict(
            # openpose25：R_SHOULDER=2, L_SHOULDER=5, MID_HIP=8
            L_SHOULDER=5, R_SHOULDER=2, MID_HIP=8,
            L_HIP=12, R_HIP=9, L_KNEE=13, R_KNEE=10, L_ANK=14, R_ANK=11,
            L_BIG=19, L_SML=20, L_HEEL=21, R_BIG=22, R_SML=23, R_HEEL=24
        ),
        "lower_body_idxs": [8, 12,13,14, 9,10,11, 19,20,21, 22,23,24],  # ★含 MID_HIP=8
        "has_feet": True
    }

def _profile_openpose18_plus_feet_134():
    return {
        "type": "openpose18_feet134",
        "idx": dict(
            L_SHOULDER=5, R_SHOULDER=2,
            R_HIP=8,  R_KNEE=9,  R_ANK=10,
            L_HIP=11, L_KNEE=12, L_ANK=13,
            L_BIG=18, L_SML=19, L_HEEL=20, R_BIG=21, R_SML=22, R_HEEL=23,
            MID_HIP=None
        ),
        "lower_body_idxs": [11,12,13, 8,9,10, 18,19,20, 21,22,23],  # MID_HIP 运行时补
        "has_feet": True
    }

def _profile_coco18_only():
    return {
        "type": "coco18",
        "idx": dict(
            L_SHOULDER=5, R_SHOULDER=2,
            L_HIP=11, R_HIP=8, L_KNEE=12, R_KNEE=9, L_ANK=13, R_ANK=10,
            MID_HIP=None
        ),
        "lower_body_idxs": [11,12,13, 8,9,10],  # MID_HIP 运行时补
        "has_feet": False
    }
# --------- 骨架选择与全身判定 ---------

def _choose_profile_for_K_ge_133(kp, vis, H) -> Dict:
    """在 133/134-shift/134-openpose18 三者之间，按‘踝-髋’可行性自动选择。"""
    candidates = _profiles_wholebody_133_and_shift() + [_profile_openpose18_plus_feet_134()]
    best, best_score = None, -1e9
    K = len(vis)
    for prof in candidates:
        idx = prof["idx"]
        ok = lambda k: (k in idx) and _ok(idx[k], vis, K)
        hips   = [kp[idx[k],1] for k in idx.keys() if ("_HIP" in k)   and ok(k)]
        knees  = [kp[idx[k],1] for k in idx.keys() if ("_KNEE" in k)  and ok(k)]
        ankles = [kp[idx[k],1] for k in idx.keys() if ("_ANK" in k)   and ok(k)]
        if not hips or not ankles:
            score = -1e9
        else:
            med_hip   = np.median(hips)
            med_ankle = np.median(ankles)
            score = (med_ankle - med_hip) / max(H,1)  # y 向下：越大越合理
            if knees:
                med_knee = np.median(knees)
                score += 0.5 * (med_knee - med_hip) / max(H,1)
        if score > best_score:
            best_score, best = score, prof
    return best

def _infer_skeleton_profile(kp, scores, H) -> Dict:
    K = np.asarray(scores).reshape(-1).shape[0]
    # 先分型，再精细选择
    if K >= 133:
        vis_dummy = _safe_vis_mask(scores, 0.0)  # 不设分数门限，只为确认位置
        return _choose_profile_for_K_ge_133(kp, vis_dummy, H)
    elif K == 25:
        return _profile_openpose25()
    elif K >= 18:
        # 很多“18 + 额外点”的实现；先尝试 openpose18+feet 的 134
        return _profile_openpose18_plus_feet_134()
    else:
        return _profile_coco18_only()

# def is_fullbody_strict(
#     keypoints: np.ndarray,
#     scores: np.ndarray,
#     H: int,
#     W: int,
#     cfg: Optional[FullBodyConfig] = None,
#     return_metrics: bool = False
# ):
#     if cfg is None:
#         cfg = FullBodyConfig()

#     kp = _xy_array(keypoints)
#     if kp.ndim != 2 or kp.shape[1] != 2:
#         return (False, {"reason":"bad_shape"}) if return_metrics else False

#     vis_all   = _safe_vis_mask(scores, cfg.kpt_score_thr)
#     vis_lower = _safe_vis_mask(scores, cfg.kpt_score_thr_lower)  # 下半身更严
#     K = len(vis_all)

#     prof = _infer_skeleton_profile(kp, scores, H)
#     idx  = prof["idx"]

#     # ---------- 1) 总可见点 ----------
#     need_total = int(np.ceil(cfg.min_total_visible_ratio * K)) if cfg.min_total_visible_abs is None \
#                  else cfg.min_total_visible_abs
#     total_vis = int(vis_all.sum())
#     if total_vis < need_total:
#         return (False, {"reason":"total_visible","total":total_vis,"req":need_total,"K":K,"profile":prof["type"]}) if return_metrics else False

#     # ---------- 2) 下半身可见点（更高阈值） ----------
#     lower_idxs = [i for i in prof["lower_body_idxs"] if i < K]
#     need_lower = max(1, int(np.ceil(cfg.min_lower_visible_ratio * len(lower_idxs))))
#     lower_vis  = int(sum(vis_lower[i] for i in lower_idxs))
#     if lower_vis < need_lower:
#         return (False, {"reason":"lower_visible","lower":lower_vis,"req":need_lower,"profile":prof["type"]}) if return_metrics else False

#     # ---------- 3) 双腿完整性（膝+踝+脚） ----------
#     def side_ok(prefix: str) -> bool:
#         k = idx.get(f"{prefix}_KNEE", -1)
#         a = idx.get(f"{prefix}_ANK",  -1)
#         feet = [idx.get(f"{prefix}_{t}", -1) for t in ("BIG","SML","HEEL") if f"{prefix}_{t}" in idx]
#         has_knee = _ok(k, vis_lower, K)
#         has_ank  = _ok(a, vis_lower, K)
#         has_foot = any(_ok(f, vis_lower, K) for f in feet)
#         return has_knee and has_ank and has_foot

#     L_ok = side_ok("L")
#     R_ok = side_ok("R")
#     if cfg.require_both_legs:
#         if not (L_ok and R_ok):
#             return (False, {"reason":"both_legs_incomplete","L":L_ok,"R":R_ok,"profile":prof["type"]}) if return_metrics else False
#     else:
#         if not (L_ok or R_ok):
#             return (False, {"reason":"one_leg_required","profile":prof["type"]}) if return_metrics else False

#     # ---------- 4) 垂直顺序与几何 ----------
#     def med_y(keys):
#         ys = [kp[idx[k],1] for k in keys if (k in idx) and _ok(idx[k], vis_lower, K)]
#         return (None if not ys else float(np.median(ys)))

#     hip_y   = med_y(["L_HIP","R_HIP"])
#     knee_y  = med_y(["L_KNEE","R_KNEE"])
#     ank_y   = med_y(["L_ANK","R_ANK"])
#     feet_y  = [kp[i,1] for k in ("L_BIG","L_SML","L_HEEL","R_BIG","R_SML","R_HEEL")
#                if (k in idx and _ok(idx[k], vis_lower, K)) for i in [idx[k]]]
#     foot_max = (None if not feet_y else float(np.max(feet_y)))

#     # 基本顺序：髋 < 膝 < 踝 < 脚（y 向下）
#     if hip_y is None or knee_y is None or ank_y is None or foot_max is None:
#         return (False, {"reason":"geometry_missing"}) if return_metrics else False

#     if (knee_y - hip_y) < cfg.min_knee_below_hip_pct * H:
#         return (False, {"reason":"knee_not_below_hip_enough","delta":float(knee_y-hip_y)}) if return_metrics else False
#     if (ank_y - knee_y) < cfg.min_ankle_below_knee_pct * H:
#         return (False, {"reason":"ankle_not_below_knee_enough","delta":float(ank_y-knee_y)}) if return_metrics else False
#     if (foot_max - ank_y) < cfg.min_foot_below_ankle_pct * H:
#         return (False, {"reason":"foot_not_below_ankle_enough","delta":float(foot_max-ank_y)}) if return_metrics else False

#     if return_metrics:
#         return True, {
#             "profile": prof["type"], "K": K,
#             "total_visible": total_vis, "req_total": need_total,
#             "lower_visible": lower_vis, "req_lower": need_lower,
#             "hip_y": hip_y, "knee_y": knee_y, "ank_y": ank_y, "foot_max": foot_max,
#         }
#     return True

def is_fullbody_strict(
    keypoints: np.ndarray,
    scores: np.ndarray,
    H: int,
    W: int,
    cfg: Optional[FullBodyConfig] = None,
    return_metrics: bool = False
):
    if cfg is None:
        cfg = FullBodyConfig()

    kp = _xy_array(keypoints)
    if kp.ndim != 2 or kp.shape[1] != 2:
        return (False, {"reason":"bad_shape"}) if return_metrics else False

    vis_all   = _safe_vis_mask(scores, cfg.kpt_score_thr)
    vis_lower = _safe_vis_mask(scores, cfg.kpt_score_thr_lower)  # 下半身更严
    K = len(vis_all)

    prof = _infer_skeleton_profile(kp, scores, H)
    idx  = prof["idx"]

    # ---------- 总可见点 ----------
    need_total = int(np.ceil(cfg.min_total_visible_ratio * K)) if cfg.min_total_visible_abs is None \
                 else cfg.min_total_visible_abs
    total_vis = int(vis_all.sum())
    if total_vis < need_total:
        return (False, {"reason":"total_visible","total":total_vis,"req":need_total,"K":K,"profile":prof["type"]}) if return_metrics else False

    # ---------- 下半身点集（把 MID_HIP 纳入；None 则忽略） ----------
    lower_idxs = list(prof["lower_body_idxs"])
    if idx.get("MID_HIP", None) is not None:
        lower_idxs = [idx["MID_HIP"]] + lower_idxs
    lower_idxs = [i for i in lower_idxs if (i is not None) and (i < K)]

    need_lower = max(1, int(np.ceil(cfg.min_lower_visible_ratio * len(lower_idxs))))
    lower_vis  = int(sum(vis_lower[i] for i in lower_idxs))

    # ---------- 双腿完整性（膝+踝+脚） ----------
    def side_ok(prefix: str) -> bool:
        k = idx.get(f"{prefix}_KNEE", -1)
        a = idx.get(f"{prefix}_ANK",  -1)
        feet = [idx.get(f"{prefix}_{t}", -1) for t in ("BIG","SML","HEEL") if f"{prefix}_{t}" in idx]
        has_knee = _ok(k, vis_lower, K)
        has_ank  = _ok(a, vis_lower, K)
        has_foot = any(_ok(f, vis_lower, K) for f in feet)
        return has_knee and has_ank and has_foot

    L_ok = side_ok("L")
    R_ok = side_ok("R")
    legs_ok = (L_ok and R_ok) if cfg.require_both_legs else (L_ok or R_ok)

    # ---------- 几何（用于“全身”通道） ----------
    def med_y(keys):
        ys = [kp[idx[k],1] for k in keys if (k in idx) and _ok(idx[k], vis_lower, K)]
        return (None if not ys else float(np.median(ys)))

    hip_y   = med_y(["L_HIP","R_HIP"])
    knee_y  = med_y(["L_KNEE","R_KNEE"])
    ank_y   = med_y(["L_ANK","R_ANK"])
    feet_y  = [kp[i,1] for k in ("L_BIG","L_SML","L_HEEL","R_BIG","R_SML","R_HEEL")
               if (k in idx and _ok(idx[k], vis_lower, K)) for i in [idx[k]]]
    foot_max = (None if not feet_y else float(np.max(feet_y)))

    # ---------- 路径 A：严格“全身” ----------
    fullbody_pass = False
    if (lower_vis >= need_lower) and legs_ok and (hip_y is not None and knee_y is not None and ank_y is not None and foot_max is not None):
            fullbody_pass = True

    # ---------- 路径 B：腰部放行（不要求膝/踝/脚） ----------
    waist_pass = False
    if cfg.allow_waist_only and not fullbody_pass:
        # 腰部点集：MID_HIP（若无则用双髋均值） + L_HIP + R_HIP
        waist_idxs = []
        if idx.get("MID_HIP", None) is not None:
            waist_idxs.append(idx["MID_HIP"])
        if "L_HIP" in idx: waist_idxs.append(idx["L_HIP"])
        if "R_HIP" in idx: waist_idxs.append(idx["R_HIP"])
        waist_idxs = [i for i in waist_idxs if (i is not None) and (i < K)]

        waist_need = max(1, int(np.ceil(cfg.waist_visible_ratio * len(waist_idxs))))
        waist_vis  = int(sum(vis_lower[i] for i in waist_idxs))

        # 躯干高度：肩 -> 髋
        sh_y = med_y(["L_SHOULDER","R_SHOULDER"])
        # MidHip 如果没有，就用双髋中位数近似
        if idx.get("MID_HIP", None) is not None and _ok(idx["MID_HIP"], vis_lower, K):
            mh_y = float(kp[idx["MID_HIP"], 1])
        else:
            hips_ys = [kp[idx[k],1] for k in ("L_HIP","R_HIP") if (k in idx) and _ok(idx[k], vis_lower, K)]
            mh_y = (None if not hips_ys else float(np.median(hips_ys)))

        if (waist_vis >= waist_need) and (sh_y is not None) and (mh_y is not None):
            waist_pass = True

    passed = fullbody_pass or waist_pass

    if return_metrics:
        return passed, {
            "profile": prof["type"], "K": K,
            "total_visible": total_vis, "req_total": need_total,
            "lower_visible": lower_vis, "req_lower": need_lower,
            "legs_ok": legs_ok,
            "hip_y": hip_y, "knee_y": knee_y, "ank_y": ank_y, "foot_max": foot_max,
            "mode": ("fullbody" if fullbody_pass else ("waist" if waist_pass else "fail"))
        }
    return passed


# ======================== 输入解析与加载 ========================
def _read_lines(fp):
    try:
        with open(fp, 'r', encoding='utf-8', errors='ignore') as f:
            return [ln.strip() for ln in f if ln.strip()]
    except Exception:
        return []

def _looks_like_csv_path_list(fp):
    lines = _read_lines(fp)[:20]
    if not lines:
        return False
    hits = sum(1 for s in lines if s.lower().endswith(".csv"))
    return hits >= max(1, len(lines)//2)

def resolve_input_csvs(csv_path_arg):
    if "," in csv_path_arg:
        parts = [p.strip() for p in csv_path_arg.split(",") if p.strip()]
        return "multi", parts
    if path.isdir(csv_path_arg):
        files = sorted(glob.glob(path.join(csv_path_arg, "*.csv")))
        if not files:
            raise FileNotFoundError(f"目录下未找到 *.csv: {csv_path_arg}")
        return "multi", files
    if not path.exists(csv_path_arg):
        raise FileNotFoundError(f"--csv_path 不存在: {csv_path_arg}")
    if _looks_like_csv_path_list(csv_path_arg):
        files = [s for s in _read_lines(csv_path_arg) if s.lower().endswith(".csv")]
        files = [f for f in files if path.exists(f)]
        if not files:
            raise ValueError(f"清单文件中没有有效的 csv 路径: {csv_path_arg}")
        return "multi", files
    return "single", csv_path_arg

def build_ray_dataset(csv_path_arg):
    mode, payload = resolve_input_csvs(csv_path_arg)
    if mode == "single":
        ds = ray.data.read_csv(payload)
        sources = [payload]
    else:
        ds = ray.data.read_csv(payload)
        sources = payload

    print(f"[INFO] 解析数据源：{len(sources)} 个 CSV")
    for pth in sources[:10]:
        print("  -", pth)
    if len(sources) > 10:
        print(f"  ... 共 {len(sources)} 个")

    # 抽样检查列
    sample = ds.take(1)
    if sample and "vid_path" not in sample[0].keys():
        raise KeyError("输入 CSV 必须包含列 'vid_path'")

    # 仅过滤视频文件存在，其余列全部保留
    ds = ds.filter(lambda r: ("vid_path" in r) and isinstance(r["vid_path"], str) and os.path.exists(r["vid_path"]))
    return ds

def load_model():
    device = 'cuda'
    backend = 'onnxruntime'
    openpose_skeleton = True
    wholebody = PoseTracker(
        Wholebody,
        det_frequency=7,
        to_openpose=openpose_skeleton,
        mode='balanced',
        backend=backend,
        tracking=False,
        device=device)
    return wholebody

def video_inference_in_memory(input_video, pose_model, record_kp=False,
                              stride=None, ratio=None):
    """
    仅执行 GPU 推理（不落盘）+ 视频级判定
      - stride: 抽帧间隔（默认 opt.frame_stride）
      - ratio : 视频级通过阈值（默认 opt.full_frame_ratio）
    返回：
      is_valid(bool): 单人且全身(视频级)
      is_fullbody(int): 视频是否全身（1/0）
      video_name(str), fps, H, W
      kp_records(list): 仅在 record_kp=True 时保存抽样帧的关键点
    """
    stride = stride if (stride is not None) else int(getattr(opt, "frame_stride", 10))
    ratio  = ratio  if (ratio  is not None) else float(getattr(opt, "full_frame_ratio", 0.5))

    video_name = path.basename(input_video).split('.')[0] if input_video else "unknown_video"
    print('======== video_name: ', video_name)

    pose_model.reset()
    vid_reader = mmcv.VideoReader(input_video)
    fps = int(vid_reader.fps)
    H, W = vid_reader[0].shape[:2]

    # 计算总抽样帧数（只对抽到的帧计数）
    total_frames = len(vid_reader)
    if total_frames <= 0:
        print(f"[warn] 空视频：{input_video}")
        return False, 0, video_name, fps, H, W, []

    total_sampled = (total_frames + stride - 1) // stride  # 向上取整
    is_single_person = True
    full_frames = 0
    valid_frames = 0
    kp_records = []
    decided = False
    is_fullbody_video_flag = 0

    for i in range(0, total_frames, stride):
        frame = vid_reader[i]
        keypoints, scores = pose_model(frame)

        # 多人：直接判无效，且不再继续
        if isinstance(keypoints, np.ndarray) and keypoints.ndim == 3 and keypoints.shape[0] > 1:
            is_single_person = False
            kp_records = []
            decided = True
            is_fullbody_video_flag = 0
            break

        # 帧级严格判定
        # try:
        flag, metrics = is_fullbody_strict(keypoints, scores, H, W, cfg=None, return_metrics=True)
        print(metrics,"metricsmetricsmetrics")
        # if valid_frames % 30 == 0: print(metrics)
        valid_frames += 1
        if flag:
            full_frames += 1
        # except Exception as e:
        #     print(f"[strict] error {video_name} frame {i}: {e}")

        if record_kp:
            kp_records.append({
                "keypoint": (keypoints.tolist() if isinstance(keypoints, np.ndarray) else keypoints),
                "score": (scores.tolist() if isinstance(scores, np.ndarray) else scores),
                "frame_idx": i
            })

        # ---- 早停判定（基于抽样帧）----
        remaining = total_sampled - valid_frames
        if remaining >= 0:
            # 最乐观：剩余全 True
            best_possible = (full_frames + remaining) / max(1, (valid_frames + remaining))
            # 最保守：剩余全 False
            worst_possible = (full_frames) / max(1, (valid_frames + remaining))

            # 任何情况下都不可能达标 -> 直接失败
            if best_possible < ratio:
                decided = True
                is_fullbody_video_flag = 0
                break

            # 任何情况下都必然达标 -> 直接成功
            if worst_possible >= ratio:
                decided = True
                is_fullbody_video_flag = 1
                break

    if not decided:
        full_ratio = (full_frames / valid_frames) if valid_frames > 0 else 0.0
        is_fullbody_video_flag = int(full_ratio >= ratio)
    else:
        # 若早停，仍打印观测到的进度
        full_ratio = (full_frames / valid_frames) if valid_frames > 0 else 0.0

    print(full_frames, "full_frames (sampled)")
    print(full_ratio,  "full_ratio (sampled)")
    is_valid = bool(is_single_person and (is_fullbody_video_flag == 1))

    print(f"视频 {video_name} 推理完成；单人={is_single_person}，抽样帧={valid_frames}/{total_sampled}，"
          f"全身帧占比={full_ratio:.2f}，最终判定={is_valid}")
    return is_valid, is_fullbody_video_flag, video_name, fps, H, W, kp_records


# ======================== MapBatches UDFs（pandas 版本） ========================
class InferencePredictor:
    """GPU 推理：输入/输出均为 pandas.DataFrame；保留原始列，追加新列"""
    def __init__(self):
        self.wholebody = load_model()
    def __call__(self, df: pd.DataFrame) -> pd.DataFrame:
        # 防御：确保有 vid_path 列
        if "vid_path" not in df.columns:
            raise KeyError("输入批次缺少列 'vid_path'")
        out_rows = []
        # 注意：不能直接 for row in df（那是列名）；要用 itertuples / to_dict('records')
        for row in df.to_dict(orient="records"):
            vid_path = row.get("vid_path")
            if isinstance(vid_path, np.ndarray):
                try:
                    vid_path = vid_path.item()
                except Exception:
                    vid_path = str(vid_path)
            if not isinstance(vid_path, str):
                vid_path = str(vid_path)
            try:
                (is_valid, is_fullbody, vid_name,
                    fps, H, W, kp_records) = video_inference_in_memory(vid_path, self.wholebody,record_kp=opt.vis)
                new_row = dict(row)
                new_row.update({
                    "is_valid": int(is_valid),
                    "is_fullbody": int(is_fullbody),
                    "video_name": vid_name,
                    "fps": int(fps),
                    "H": int(H),
                    "W": int(W),
                    "kp_records": kp_records if opt.vis else [],  
                })
                out_rows.append(new_row)
            except Exception as e:
                print(f"!!!!!!!!!!!! Error process {vid_path}")
                print('Reason:', e)
                new_row = dict(row)
                new_row.update({
                    "is_valid": 0,
                    "is_fullbody": 0,
                    "video_name": path.basename(vid_path).split('.')[0] if vid_path else "",
                    "fps": 0,
                    "H": 0,
                    "W": 0,
                    "kp_records": [],
                })
                out_rows.append(new_row)
        return pd.DataFrame(out_rows)

VIS_KPT_THR = 0.4
def batch_visualization_in_memory(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df

    need = df[df.get("is_valid", 0) == 1]
    for _, row in need.iterrows():
        vid_path = row["vid_path"]
        try:
            vid_reader = mmcv.VideoReader(vid_path)
        except Exception as e:
            print(f"无法读取视频 {vid_path}: {e}")
            continue

        fps = int(row.get("fps", 0)) or int(vid_reader.fps)
        H = int(row.get("H", 0)) or int(vid_reader[0].shape[0])
        W = int(row.get("W", 0)) or int(vid_reader[0].shape[1])
        kp_list = row.get("kp_records", [])
        if not isinstance(kp_list, list) or len(kp_list) == 0:
            print(f"无关键点数据，跳过可视化：{vid_path}")
            continue

        video_name = row.get("video_name", path.basename(vid_path).split('.')[0])
        subdir = "fullbody" if int(row.get("is_fullbody", 0)) == 1 else "halfbody"
        vis_save_path = os.path.join(opt.save_path, subdir)
        os.makedirs(vis_save_path, exist_ok=True)
        save_mp4 = path.join(vis_save_path, f'{video_name}_vis.mp4')
        if os.path.exists(save_mp4):
            print(f"可视化已存在，跳过: {save_mp4}")
            continue

        # === 核心修复 1：根据抽帧步长调整输出 FPS，避免“视频变短” ===
        stride = max(1, int(getattr(opt, "frame_stride", 1)))
        out_fps = max(1, int(round(fps / stride)))

        writer = (
            ffmpeg
            .input('pipe:', format='rawvideo', pix_fmt='rgb24',
                   s=f'{W}x{H}', r=out_fps)
            .output(save_mp4, vcodec='libx264', pix_fmt='yuv420p',
                    video_bitrate="1M", r=out_fps, loglevel='quiet')
            .overwrite_output()
            .run_async(pipe_stdin=True)
        )

        try:
            # === 核心修复 2：按我们保存的 frame_idx 精确取原帧 ===
            for rec in kp_list:
                frame_idx = int(rec.get("frame_idx", -1))
                if frame_idx < 0 or frame_idx >= len(vid_reader):
                    continue
                frame = vid_reader[frame_idx]

                kp = np.array(rec["keypoint"])
                scores = np.array(rec["score"])

                # === 核心修复 3：合理的关键点置信度阈值，不要用 3！===
                img_show = draw_skeleton(
                    frame.copy(), kp, scores,
                    openpose_skeleton=True,
                    kpt_thr=VIS_KPT_THR
                )

                # BGR->RGB 给 ffmpeg
                writer.stdin.write(np.ascontiguousarray(img_show[:, :, ::-1]).tobytes())

            writer.stdin.close()
            writer.wait()
            print(f"可视化完成: {save_mp4}")
        except Exception as e:
            print(f"可视化过程错误 {save_mp4}: {e}")
            try:
                writer.stdin.close()
            except Exception:
                pass

    return df


def strip_heavy_fields(df: pd.DataFrame) -> pd.DataFrame:
    if "kp_records" in df.columns:
        return df.drop(columns=["kp_records"])
    return df

# ======================== 主流程 ========================
if __name__ == "__main__":
    ray.init(
        address="auto",
        runtime_env={
            "env_vars": {
                "PYTHONPATH": ":".join([
                    '/mnt/cfs/shanhai/zhouyang/DataProcess/'
                    # '/mnt/cfs/shanhai/lihaoran/Data_process/pipeline_for_openhuman/utils/'
                ]),
            }
        }
    )

    print("===== 开始流式处理（关键点不落盘；保留所有原始列；pandas 批） =====")
    os.makedirs(opt.save_path, exist_ok=True)
    os.makedirs(opt.write_csv_dir, exist_ok=True)

    samples = build_ray_dataset(opt.csv_path)
    total = samples.count()
    print("samples.count =", total)
    if total == 0:
        print("输入 CSV 为空或均为无效路径，退出。")
        ray.shutdown()
        sys.exit(0)

    # 合理分区
    target_parts = max(total // 2, 1)
    samples = samples.repartition(target_parts)

    # GPU：推理（统一 pandas batch）
    predictions = samples.map_batches(
        InferencePredictor,
        batch_size=opt.batch_size,
        num_gpus=1,
        concurrency=opt.gpu_concurrency,
        batch_format="pandas",
    )

    # CPU：可视化（pandas batch）
    if opt.vis:
        predictions = predictions.map_batches(
            batch_visualization_in_memory,
            batch_size=opt.batch_size,
            num_cpus=2,
            concurrency=opt.cpu_concurrency,
            batch_format="pandas",
        )

    # 写 CSV 前：剔除大字段（保留原始列 + 新增列）
    light = predictions.map_batches(
        strip_heavy_fields,
        batch_size=opt.batch_size,
        num_cpus=1,
        concurrency=opt.cpu_concurrency,
        batch_format="pandas",
    )

    light.write_csv(opt.write_csv_dir, min_rows_per_file=1)

    print("\n===== 全部流程完成 =====")
    ray.shutdown()
