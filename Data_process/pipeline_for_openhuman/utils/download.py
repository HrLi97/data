from huggingface_hub import snapshot_download
snapshot_download(
    repo_id="zxbsmk/human_videos",
    repo_type="dataset",
    local_dir="/mnt/cfs/shanhai/lihaoran/data/human_videos/vvt/",
    allow_patterns=["vvt/**"],
)