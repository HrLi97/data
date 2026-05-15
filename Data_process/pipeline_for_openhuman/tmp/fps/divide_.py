import pandas as pd
import math

# 读取原始 CSV 文件
input_file = '/mnt/cfs/shanhai/lihaoran/Data_process/pipeline_for_openhuman/tmp/fps/0919_openhuman_one_human_all_25fps.csv'  # 替换为你的 CSV 文件路径
df = pd.read_csv(input_file)

# 计算每份的行数（向上取整，确保覆盖所有行）
total_rows = len(df)
rows_per_file = math.ceil(total_rows / 10)

# 分割并保存为 10 个文件
for i in range(10):
    start_index = i * rows_per_file
    end_index = start_index + rows_per_file
    chunk = df.iloc[start_index:end_index]
    
    # 如果 chunk 为空（比如总行数不能被10整除时最后几份可能为空），跳过保存
    if chunk.empty:
        break
        
    output_file = f'/mnt/cfs/shanhai/lihaoran/Data_process/pipeline_for_openhuman/tmp/fps/open_part/0919_openhuman_one_human_all_25fps_part_{i+1}.csv'
    chunk.to_csv(output_file, index=False)
    print(f'已保存: {output_file}（{len(chunk)} 行）')