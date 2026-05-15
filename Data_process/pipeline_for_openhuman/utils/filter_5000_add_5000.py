# select_5000_by_person_incremental.py
import os
import argparse
import random
import pandas as pd

def nth_path_segment(p: str, n: int):
    parts = [seg for seg in p.replace("\\", "/").split("/") if seg != ""]
    return parts[n - 1] if 1 <= n <= len(parts) else None

def extract_person_from_vid_path(vid_path: str) -> str:
    base = os.path.basename(vid_path)
    name = base.split("_", 1)[0] if "_" in base else os.path.splitext(base)[0]
    return name

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input_csv", default="/mnt/cfs/shanhai/lihaoran/Data_process/pipeline_for_openhuman/tmp/filter_halfbody/ray_log/0922.csv", help="原始完整数据CSV")
    ap.add_argument("--existing_csv", default="/mnt/cfs/shanhai/lihaoran/Data_process/pipeline_for_openhuman/tmp/filter_halfbody/ray_log/0922_5000_with_audio.csv", help="已存在的已选数据CSV（用于排除和计数）")
    ap.add_argument("--output_csv", default="/mnt/cfs/shanhai/lihaoran/Data_process/pipeline_for_openhuman/tmp/filter_halfbody/ray_log/0922_5000_with_audio_add_5000.csv", help="新增的5000条输出路径")
    ap.add_argument("--sample_size", type=int, default=5000)
    ap.add_argument("--cap_per_person", type=int, default=300)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--vid_path_col", type=str, default="vid_path")
    args = ap.parse_args()

    random.seed(args.seed)
    
    
    # 读取原始数据
    df_full = pd.read_csv(args.input_csv, encoding="utf-8")
    if args.vid_path_col not in df_full.columns:
        raise ValueError(f"CSV缺少列: {args.vid_path_col}")

    df_full = df_full.drop_duplicates(subset=[args.vid_path_col]).copy()
    df_full["person"] = df_full[args.vid_path_col].astype(str).apply(extract_person_from_vid_path)

    # 读取已有选择
    if os.path.exists(args.existing_csv):
        df_existing = pd.read_csv(args.existing_csv, encoding="utf-8")
        if args.vid_path_col not in df_existing.columns:
            raise ValueError(f"existing_csv 缺少列: {args.vid_path_col}")
        # 重新提取 person，确保一致性
        df_existing["person"] = df_existing[args.vid_path_col].astype(str).apply(extract_person_from_vid_path)
        existing_paths = set(df_existing[args.vid_path_col].astype(str))
        existing_person_counts = df_existing["person"].value_counts().to_dict()
    else:
        existing_paths = set()
        existing_person_counts = {}

    # 排除已选
    df_candidate = df_full[~df_full[args.vid_path_col].astype(str).isin(existing_paths)].copy()

    print(f"原始数据: {len(df_full)}")
    print(f"已有样本: {len(existing_paths) if os.path.exists(args.existing_csv) else 0}")
    print(f"候选池（未选）: {len(df_candidate)}")

    # 对每个候选人，计算还能选多少条
    def remaining_quota(person):
        already = existing_person_counts.get(person, 0)
        return max(0, args.cap_per_person - already)

    # 为候选数据打上剩余配额
    df_candidate["remaining_quota"] = df_candidate["person"].apply(remaining_quota)
    # 过滤掉配额为0的人
    df_candidate = df_candidate[df_candidate["remaining_quota"] > 0].copy()

    # 按人分组，每组最多取 remaining_quota 条（先打乱）
    grouped = []
    for person, g in df_candidate.groupby("person", sort=False):
        quota = remaining_quota(person)
        g_shuffled = g.sample(frac=1.0, random_state=random.randint(0, 10**9))
        grouped.append(g_shuffled.head(quota))
    
    if grouped:
        eligible = pd.concat(grouped, axis=0, ignore_index=True)
    else:
        eligible = pd.DataFrame()

    print(f"符合配额的候选条目: {len(eligible)}")

    # 从中随机选 sample_size 条
    if len(eligible) > args.sample_size:
        result = eligible.sample(n=args.sample_size, random_state=args.seed)
    else:
        result = eligible
        print(f"⚠️ 候选不足 {args.sample_size}，仅选出 {len(result)} 条")

    # 保存新增部分
    result.to_csv(args.output_csv, index=False, encoding="utf-8")

    # 汇总
    new_counts = result["person"].value_counts()
    total_after = {p: existing_person_counts.get(p, 0) + new_counts.get(p, 0) for p in set(existing_person_counts.keys()) | set(new_counts.index)}
    over_cap = {p: c for p, c in total_after.items() if c > args.cap_per_person}
    if over_cap:
        print("❌ 错误：发现超限人员（不应发生）:", over_cap)
    else:
        print("✅ 每人总数未超上限")

    print(f"\n新增样本数: {len(result)} → {args.output_csv}")
    print("Top 20 新增人名:")
    print(new_counts.head(20))

if __name__ == "__main__":
    main()