# save as add_a100_path.py
import csv, argparse, os, sys

OLD_PREFIX = "http://10.1.200.150/shanhai/ruidi/datasets/OpenHumanVid/clips"
NEW_PREFIX = "/mnt/cfs/shanhai/lihaoran/data/OpenHumanVid-final"

def main():
    ap = argparse.ArgumentParser(description="Copy video_path to loca_path_a100 with prefix remap.")
    ap.add_argument("input_csv", help="输入 CSV 路径（必须包含 video_path 列）")
    ap.add_argument("-o", "--output_csv", help="输出 CSV 路径（默认 <输入名>_with_a100.csv）")
    ap.add_argument("--inplace", action="store_true", help="原地修改（覆盖原文件）")
    args = ap.parse_args()

    in_csv = args.input_csv
    out_csv = args.output_csv or (in_csv if args.inplace else os.path.splitext(in_csv)[0] + "_with_a100.csv")
    tmp_csv = in_csv + ".tmp" if args.inplace else out_csv

    with open(in_csv, "r", newline="", encoding="utf-8") as f_in, \
         open(tmp_csv, "w", newline="", encoding="utf-8") as f_out:
        reader = csv.DictReader(f_in)
        if not reader.fieldnames or "video_path" not in reader.fieldnames:
            sys.exit("错误：CSV 不含 video_path 列。")

        # 将新列插到 video_path 后面，若已存在则覆盖
        fields = reader.fieldnames[:]
        if "loca_path_a100" not in fields:
            idx = fields.index("video_path") + 1
            fields = fields[:idx] + ["loca_path_a100"] + fields[idx:]

        writer = csv.DictWriter(f_out, fieldnames=fields)
        writer.writeheader()

        for row in reader:
            fp = row.get("video_path", "")
            # 复制并进行前缀替换（其他不匹配的行保持原样）
            row["loca_path_a100"] = fp.replace(OLD_PREFIX, NEW_PREFIX)
            writer.writerow(row)

    if args.inplace:
        os.replace(tmp_csv, in_csv)
        print(f"已原地更新：{in_csv}")
    else:
        print(f"已写出：{out_csv}")

if __name__ == "__main__":
    main()
