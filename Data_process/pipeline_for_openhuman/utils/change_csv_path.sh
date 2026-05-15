#!/usr/bin/env bash
set -euo pipefail

CSV_DIR="/mnt/cfs/shanhai/lihaoran/Data_process/pipeline_for_openhuman/data/open_human_all/all_csv_local"

OLD="/mnt/cfs/shanhai/lihaoran/data/OpenHumanVid/OpenHumanVid/clips/"
NEW="/mnt/cfs/shanhai/lihaoran/data/OpenHumanVid-final/"

# 可先预览命中文件数（可选）
# grep -RIl --include="*.csv" -F "$OLD" "$CSV_DIR" | wc -l

# 并行原地替换（无 .bak 备份）
find "$CSV_DIR" -type f -name "*.csv" -print0 \
  | xargs -0 -P 128 -I{} sed -i "s|$OLD|$NEW|g" {}

# 校验是否还有旧前缀（应无输出）
grep -RIl --include="*.csv" -F "$OLD" "$CSV_DIR" || echo "✅ 替换完成"
