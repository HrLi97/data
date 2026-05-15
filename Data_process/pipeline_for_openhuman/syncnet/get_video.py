import oss2
import pandas as pd
import os

def download_from_oss(oss_url, local_path, oss_auth, oss_bucket_name):
    """
    从 OSS 下载文件。
    :param oss_url: OSS 上的文件路径
    :param local_path: 本地保存路径
    :param oss_auth: OSS 的认证对象
    :param oss_bucket_name: OSS 的存储桶名称
    """
    bucket = oss2.Bucket(oss_auth, f'https://{oss_bucket_name}.oss-cn-beijing.aliyuncs.com', oss_bucket_name)
    # object_name = oss_url.split(oss_bucket_name + '.oss-cn-beijing.aliyuncs.com/')[-1]
    object_name = oss_url.replace(f'https://{oss_bucket_name}.oss-cn-beijing.aliyuncs.com/', '')

    # 下载到本地
    bucket.get_object_to_file(object_name, local_path)
    print(f"已从 OSS 下载文件: {oss_url} 到 {local_path}")
    return local_path

auth = oss2.Auth('TmCrrtYpiMQ1aB1O', 'ud6tj4EQuOpA3NNFfMNo0E4zCYdyI6Lt')
bucket_name = 'shanhai'
local_path = '/home/ubuntu/MyFiles/ruidi/syncnet_python/processvideo'
csv_file_path = 'douyin_sing_data_oss.csv'

df = pd.read_csv(csv_file_path)

# Extract video file URLs
video_urls = df['videofile'].tolist()

# Loop through each URL and call the download function
for url in video_urls:
     # Extract the filename from the URL
    filename = url.split('/')[-1]  # Get the last part of the URL
    filename = os.path.splitext(filename)[0] + '.mp4'  # Change the extension to .mp4
    path = os.path.join(local_path, filename)
    download_from_oss(url, path, auth, bucket_name)