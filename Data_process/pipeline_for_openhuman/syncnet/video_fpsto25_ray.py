
import csv
import os
import argparse
import ray

def process(vid_url, output_folder):
    vid_name = os.path.basename(vid_url)
    up_name = os.path.dirname(vid_url).split('/')[-1]
    os.makedirs(os.path.join(output_folder, up_name), exist_ok=True)
    output_file = os.path.join(output_folder, up_name, vid_name)

    # command = [
    #     'ffmpeg',
    #     '-i', vid_url,
    #     '-vf', f"fps={25}",
    #     '-c:v', 'libx264',
    #     '-c:a', 'copy',
    #     '-crf', '10',
    #     '-preset', 'veryfast',
    #     output_file
    # ]

    command = f"ffmpeg -i {vid_url} -vf fps=25 -c:v libx264 -c:a copy -crf 10 -preset veryfast {output_file}"
    os.system(command)


parser = argparse.ArgumentParser()
parser.add_argument('--store_dir', default="/home/ubuntu/MyFiles/ruidi/datasets/teeth_and_mouth/batch-1/video/")
parser.add_argument('--is_local', default=False)

args = parser.parse_args()

class Worker:
    def __init__(self):
        pass

    def __call__(self, item):
        if args.is_local:
            vid_path = item['http_url']
        else:
            vid_path = item['http_url'][0]
        
        try:
            process(vid_path, args.store_dir)

            item['status'] = [1]
        except Exception as e:
            print(f"!!!!!!!!! Error process {vid_path}")
            print('Reason:', e)
            item['status'] = [0]
        return item


csv_file_path = "/home/ubuntu/MyFiles/ruidi/ClipValidation/csv/mark_1_videos.csv"

if args.is_local:
    samples = list(csv.DictReader(open(csv_file_path, "r", encoding="utf-8-sig")))
    worker = Worker()
    for item in samples:
        worker(item)

else:
    samples = ray.data.read_csv(csv_file_path)
    predictions = samples.map_batches(
        Worker,
        num_cpus=1,
        batch_size=1,
        concurrency=48,
    )

    predictions.write_csv("/home/ubuntu/MyFiles/ruidi/log/teeth_and_mouth/video_25fps/")
