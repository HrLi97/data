import pandas as pd
import argparse

def main():
    parser = argparse.ArgumentParser(description="检查并去重CSV文件")
    parser.add_argument("--input", default="/mnt/cfs/shanhai/lihaoran/Data_process/pipeline_for_openhuman/tmp/filter_halfbody/ray_log/0922_5000_with_audio_add_5000.csv", help="输入CSV路径")
    parser.add_argument("--output", default="/mnt/cfs/shanhai/lihaoran/Data_process/pipeline_for_openhuman/tmp/filter_halfbody/ray_log/0922_5000_with_audio_add_5000_quchong.csv", help="输出去重后CSV路径")
    parser.add_argument("--subset", nargs="*", help="指定用于判断重复的列名（默认全部列）")
    parser.add_argument("--keep", choices=["first", "last", "False"], default="first",
                        help="保留重复项中的哪一行：first（默认）、last，或False（全部删除）")
    args = parser.parse_args()

    # 读取数据
    df = pd.read_csv(args.input, encoding="utf-8")
    print(f"原始行数: {len(df)}")

    # 确定去重依据的列
    subset_cols = args.subset if args.subset else df.columns.tolist()

    # 检查重复行数量
    duplicated_mask = df.duplicated(subset=subset_cols, keep=False)
    num_duplicates = duplicated_mask.sum()
    print(f"重复行数（所有重复实例）: {num_duplicates}")

    # 去重
    keep_param = False if args.keep == "False" else args.keep
    df_dedup = df.drop_duplicates(subset=subset_cols, keep=keep_param).reset_index(drop=True)
    print(f"去重后行数: {len(df_dedup)}")

    # 保存
    df_dedup.to_csv(args.output, index=False, encoding="utf-8")
    print(f"去重结果已保存至: {args.output}")

if __name__ == "__main__":
    main()