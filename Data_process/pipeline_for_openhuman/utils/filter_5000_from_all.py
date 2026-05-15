# select_5000_by_person.py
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
    ap.add_argument("--input_csv", default="/mnt/cfs/shanhai/lihaoran/Data_process/pipeline_for_openhuman/tmp/filter_halfbody/ray_log/0922.csv")
    ap.add_argument("--output_csv", default="/mnt/cfs/shanhai/lihaoran/Data_process/pipeline_for_openhuman/tmp/filter_halfbody/ray_log/0922_5000.csv")
    ap.add_argument("--sample_size", type=int, default=5000)
    ap.add_argument("--cap_per_person", type=int, default=300)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--vid_path_col", type=str, default="vid_path")
    args = ap.parse_args()

    random.seed(args.seed)

    df = pd.read_csv(args.input_csv, encoding="utf-8")
    if args.vid_path_col not in df.columns:
        raise ValueError(f"CSV缺少列: {args.vid_path_col}")

    df = df.drop_duplicates(subset=[args.vid_path_col]).copy()

    df["person"] = df[args.vid_path_col].astype(str).apply(extract_person_from_vid_path)
    df["seg6"] = df[args.vid_path_col].astype(str).apply(lambda p: nth_path_segment(p, 6))

    grouped = []
    for person, g in df.groupby("person", sort=False):
        g = g.sample(frac=1.0, random_state=random.randint(0, 10**9))  # 打乱
        grouped.append(g.head(args.cap_per_person))
    eligible = pd.concat(grouped, axis=0, ignore_index=True)

    if len(eligible) > args.sample_size:
        result = eligible.sample(n=args.sample_size, random_state=args.seed)
    else:
        result = eligible

    # 保存
    result.to_csv(args.output_csv, index=False, encoding="utf-8")

    # 简单汇总
    per_counts = result["person"].value_counts().sort_values(ascending=False)
    print(f"输入总数: {len(df)}，可候选(<=每人{args.cap_per_person}): {len(eligible)}")
    print(f"最终输出: {len(result)} → {args.output_csv}")
    print("\nTop 20 人名计数（每人不超过上限）:")
    print(per_counts.head(20))

    # 可选：检查是否有超限（理论不会）
    over_cap = per_counts[per_counts > args.cap_per_person]
    if not over_cap.empty:
        print("\n⚠️ 发现超限人名（应当不会出现）：")
        print(over_cap)

if __name__ == "__main__":
    main()
