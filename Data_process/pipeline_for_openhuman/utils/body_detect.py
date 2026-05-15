from dataclasses import dataclass
from typing import Dict, Tuple, Optional
import numpy as np


# Body 17: 0~16；Foot 6: 17~22；Face 68: 23~90；LHand 21: 91~111；RHand 21: 112~132
# 这里只用到 Body 与 Foot 部分的下标
L_HIP, R_HIP   = 11, 12
L_KNEE, R_KNEE = 13, 14
L_ANK, R_ANK   = 15, 16
L_BIG, L_SML, L_HEEL = 17, 18, 19
R_BIG, R_SML, R_HEEL = 20, 21, 22

LOWER_LEG_IDXS = [L_HIP, L_KNEE, L_ANK, R_HIP, R_KNEE, R_ANK]
FOOT_IDXS = [L_BIG, L_SML, L_HEEL, R_BIG, R_SML, R_HEEL]
LOWER_BODY_IDXS = LOWER_LEG_IDXS + FOOT_IDXS  # 共 12 点

@dataclass
class FullBodyConfig:
    # 置信度阈值
    kpt_score_thr: float = 0.35

    # 总可见点数（更严格，建议 ≥32）
    min_total_visible: int = 68

    # 下半身可见点数（12 点里至少这么多）
    min_lower_visible: int = 9   # 10 更严

    # 几何：相对图像高度的最小垂直间距
    min_ankle_below_hip_pct: float  = 0.06  # 踝 比 髋 低至少 6%H
    min_foot_below_ankle_pct: float = 0.025 # 脚 比 踝 低至少 2.5%H
    min_knee_below_hip_pct: float   = 0.03  # 膝 比 髋 低至少 3%H（可选）
    min_ankle_below_knee_pct: float = 0.02  # 踝 比 膝 低至少 2%H（可选）

    # 可选：双脚水平分离度（相对髋宽），卡通脚靠得很近可关掉
    use_foot_separation: bool = False
    min_foot_sep_vs_hip: float = 0.60       # feet_sep >= 0.6 * hip_width

    # 是否要求左右两条腿都满足“膝+踝”可见
    require_both_legs: bool = True

def strict_fullbody_config() -> FullBodyConfig:
    return FullBodyConfig()

def _safe_vis_mask(scores: np.ndarray, thr: float) -> np.ndarray:
    """将 scores 规整为 (K,) 可见掩码（兼容 (1,K,1)/(1,K)/(K,D) 等形状）。"""
    sc = np.asarray(scores)
    if sc.ndim == 3 and sc.shape[0] == 1:
        sc = sc[0, :, :]
    if sc.ndim == 2 and sc.shape[0] == 1:
        sc = sc[0, :]
    if sc.ndim == 2:
        sc = sc.max(axis=1)  # (K,D) -> (K,)
    sc = sc.reshape(-1)
    return sc >= thr

def _xy_array(keypoints: np.ndarray) -> np.ndarray:
    kp = np.asarray(keypoints)
    if kp.ndim == 3 and kp.shape[0] == 1:
        kp = kp[0]
    return kp  # 期望 (K,2)

def _ok(idx: int, vis: np.ndarray, K: int) -> bool:
    return (0 <= idx < K) and bool(vis[idx])

def _avg_xy(idxs, kp, vis):
    xs, ys = [], []
    for i in idxs:
        if i < len(vis) and vis[i]:
            xs.append(kp[i,0]); ys.append(kp[i,1])
    if xs:
        return float(np.mean(xs)), float(np.mean(ys))
    return None, None

def _dist(a: Tuple[float,float], b: Tuple[float,float]) -> Optional[float]:
    if a[0] is None or b[0] is None: return None
    return float(np.hypot(a[0]-b[0], a[1]-b[1]))

def is_fullbody_strict(
    keypoints: np.ndarray,
    scores: np.ndarray,
    cfg: Optional[FullBodyConfig] = None,
    return_metrics: bool = False
):
    """
    帧级“全身”严格判定（位置几何版）。
    返回：flag 或 (flag, metrics)。metrics 便于日志排查。
    """
    if cfg is None:
        cfg = strict_fullbody_config()

    # —— 归一化到单人 (K,2)/(K,) ——（如果你已有 _to_single_person_kp_scores，可用它）
    kp = _xy_array(keypoints)
    if kp.ndim != 2 or kp.shape[1] != 2:
        return (False, {}) if return_metrics else False

    vis = _safe_vis_mask(scores, cfg.kpt_score_thr)
    K = len(vis)

    # 1) 总可见点数
    total_vis = int(vis.sum())
    if total_vis < cfg.min_total_visible:
        return (False, {"reason": "total_visible", "total": total_vis}) if return_metrics else False

    # 2) 下半身可见点数
    lower_vis = int(sum(vis[i] for i in LOWER_BODY_IDXS if i < K))
    if lower_vis < cfg.min_lower_visible:
        return (False, {"reason": "lower_visible", "lower": lower_vis}) if return_metrics else False

    # 3) 双侧完整性（至少“膝+踝”）
    L_leg_ok = _ok(L_KNEE, vis, K) and _ok(L_ANK, vis, K)
    R_leg_ok = _ok(R_KNEE, vis, K) and _ok(R_ANK, vis, K)
    if cfg.require_both_legs:
        if not (L_leg_ok and R_leg_ok):
            return (False, {"reason": "both_legs_incomplete", "L": L_leg_ok, "R": R_leg_ok}) if return_metrics else False
    else:
        if not (L_leg_ok or R_leg_ok):
            return (False, {"reason": "one_leg_required"}) if return_metrics else False

    # 4) 双脚证据（左右脚至少出现一个趾/跟）
    L_foot_ok = any(_ok(i, vis, K) for i in [L_BIG, L_SML, L_HEEL])
    R_foot_ok = any(_ok(i, vis, K) for i in [R_BIG, R_SML, R_HEEL])
    if not (L_foot_ok and R_foot_ok):
        return (False, {"reason": "feet_missing", "L": L_foot_ok, "R": R_foot_ok}) if return_metrics else False

    # 5) 几何关系（y 向下）
    hips_y   = [kp[i,1] for i in [L_HIP, R_HIP] if _ok(i, vis, K)]
    knees_y  = [kp[i,1] for i in [L_KNEE, R_KNEE] if _ok(i, vis, K)]
    ankles_y = [kp[i,1] for i in [L_ANK, R_ANK] if _ok(i, vis, K)]
    feet_y   = [kp[i,1] for i in FOOT_IDXS       if _ok(i, vis, K)]

    med_hip   = np.median(hips_y)   if hips_y   else None
    med_knee  = np.median(knees_y)  if knees_y  else None
    med_ankle = np.median(ankles_y) if ankles_y else None
    max_foot  = np.max(feet_y)      if feet_y   else None

    if med_hip is not None and med_ankle is not None:
        if (med_ankle - med_hip) < cfg.min_ankle_below_hip_pct * H:
            return (False, {"reason": "ankle_not_below_hip_enough",
                            "delta": float(med_ankle - med_hip)}) if return_metrics else False

    if med_ankle is not None and max_foot is not None:
        if (max_foot - med_ankle) < cfg.min_foot_below_ankle_pct * H:
            return (False, {"reason": "foot_not_below_ankle_enough",
                            "delta": float(max_foot - med_ankle)}) if return_metrics else False

    if med_hip is not None and med_knee is not None:
        if (med_knee - med_hip) < cfg.min_knee_below_hip_pct * H:
            return (False, {"reason": "knee_not_below_hip_enough"}) if return_metrics else False
    if med_knee is not None and med_ankle is not None:
        if (med_ankle - med_knee) < cfg.min_ankle_below_knee_pct * H:
            return (False, {"reason": "ankle_not_below_knee_enough"}) if return_metrics else False

    # 6) （可选）双脚水平分离度 vs 髋宽
    if cfg.use_foot_separation:
        L_foot_xy = _avg_xy([L_BIG, L_SML, L_HEEL], kp, vis)
        R_foot_xy = _avg_xy([R_BIG, R_SML, R_HEEL], kp, vis)
        hip_L     = (kp[L_HIP,0], kp[L_HIP,1]) if _ok(L_HIP, vis, K) else (None, None)
        hip_R     = (kp[R_HIP,0], kp[R_HIP,1]) if _ok(R_HIP, vis, K) else (None, None)
        feet_sep  = _dist(L_foot_xy, R_foot_xy)
        hip_width = _dist(hip_L, hip_R)
        if (feet_sep is not None) and (hip_width is not None) and hip_width > 1e-6:
            if feet_sep < cfg.min_foot_sep_vs_hip * hip_width:
                return (False, {"reason": "feet_separation_small",
                                "feet_sep": feet_sep, "hip_width": hip_width}) if return_metrics else False

    if return_metrics:
        return True, {
            "total_visible": total_vis,
            "lower_visible": lower_vis,
            "L_leg_ok": L_leg_ok, "R_leg_ok": R_leg_ok,
            "L_foot_ok": L_foot_ok, "R_foot_ok": R_foot_ok,
            "med_hip": med_hip, "med_knee": med_knee, "med_ankle": med_ankle,
            "max_foot": max_foot
        }
    return True
