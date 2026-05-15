# fix_path_prefix.py
# -*- coding: utf-8 -*-
import os, glob, re, shutil
import pandas as pd

def fix_one_csv(path, base_url, local_base, create_backup=True):
    # 读入（宽容坏行），全部按字符串处理，避免数值被格式化
    df = pd.read_csv(path, dtype=str, engine="python", on_bad_lines="skip")
    if "path" not in df.columns:
        print(f"[跳过] {path} 缺少 path 列")
        return 0, 0

    before = df["path"].fillna("")
    mask = before.str.startswith(base_url)
    n_total = len(df)
    n_hit = int(mask.sum())
    if n_hit == 0:
        print(f"[无改动] {path}")
        return n_total, 0

    # 仅替换前缀（保持后缀不变）
    df.loc[mask, "path"] = before.loc[mask].str.replace(
        "^" + re.escape(base_url), local_base, regex=True
    )

    # # 备份
    # if create_backup:
    #     bak = path + ".bak"
    #     if not os.path.exists(bak):
    #         shutil.copy2(path, bak)

    # 原子写回
    tmp = path + ".tmp"
    df.to_csv(tmp, index=False, encoding="utf-8-sig", lineterminator="\n")
    os.replace(tmp, path)

    print(f"[已修改] {path}  命中 {n_hit}/{n_total}")
    return n_total, n_hit


def fix_dir(in_dir,
            base_url="http://10.1.200.150/shanhai/ruidi/datasets/OpenHumanVid",
            local_base="/mnt/cfs/shanhai/lihaoran/data/OpenHumanVid/OpenHumanVid",
            pattern="*.csv",
            create_backup=True):
    csvs = sorted(glob.glob(os.path.join(in_dir, pattern)))
    if not csvs:
        print(f"[提示] 目录下没有匹配的 CSV：{in_dir}/{pattern}")
        return

    total_rows = 0
    total_hits = 0
    for p in csvs:
        n_all, n_hit = fix_one_csv(p, base_url, local_base, create_backup=create_backup)
        total_rows += n_all
        total_hits += n_hit

    print("==== 汇总 ====")
    print(f"文件数: {len(csvs)}")
    print(f"总行数: {total_rows}")
    print(f"替换数: {total_hits}")


if __name__ == "__main__":
    # 你的目录
    IN_DIR = "/mnt/cfs/shanhai/lihaoran/Data_process/pipeline_for_openhuman/data/open_human_all/all_csv_local"
    BASE_URL = "http://10.1.200.150/shanhai/ruidi/datasets/OpenHumanVid"
    LOCAL_BASE = "/mnt/cfs/shanhai/lihaoran/data/OpenHumanVid/OpenHumanVid"

    fix_dir(IN_DIR, base_url=BASE_URL, local_base=LOCAL_BASE, pattern="*.csv", create_backup=True)
