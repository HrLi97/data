import pandas as pd

# 1. 加载两个 CSV
df_target = pd.read_csv("/mnt/cfs/shanhai/lihaoran/Data_process/pipeline_for_openhuman/tmp/filter_halfbody/ray_log/0922_5000.csv")
df_source = pd.read_csv("/mnt/cfs/shanhai/lihaoran/Data_process/pipeline_for_openhuman/tmp/extract_audio_embeds_v2_ray.csv")

# 2. 检查列名（确保 df_source 有你需要的列）
print("Source columns:", df_source.columns.tolist())
print("Target columns:", df_target.columns.tolist())

# 假设 df_source 有 'vid_path', 'audio_emb_path', 'audio_wav_path'
# 如果列名不同，请替换下面的列名

# 3. 以 vid_path 为键进行左连接（保留 df_target 所有行）
df_merged = df_target.merge(
    df_source[['vid_path', 'audio_emb_path', 'audio_wav_path']],  # 只选需要的列
    on='vid_path',
    how='left'  # 左连接：保留 df_target 所有行，匹配不到的填 NaN
)

# 4. 检查合并结果
print("合并后形状:", df_merged.shape)
print("新增列是否有空值？")
print(df_merged[['audio_emb_path', 'audio_wav_path']].isnull().sum())

# 5. 保存结果（覆盖原文件或另存）
output_path = "/mnt/cfs/shanhai/lihaoran/Data_process/pipeline_for_openhuman/tmp/filter_halfbody/ray_log/0922_5000_with_audio.csv"
df_merged.to_csv(output_path, index=False)

print(f"✅ 已保存到: {output_path}")