
import numpy as np
import os
import imageio
import cv2
import ray
import csv
from decord import VideoReader, cpu
import argparse
import ffmpeg
import json
import jsonlines
import pandas as pd
import gc
import face_alignment
# os.environ["CUDA_VISIBLE_DEVICES"] = "0"

def get_h_w_fps(vid_path):
    probe = ffmpeg.probe(vid_path)
    video_stream = next((stream for stream in probe['streams'] if stream['codec_type'] == 'video'), None)

    # 提取宽度、高度和帧率
    assert video_stream is not None, "未找到视频流"
    width = int(video_stream['width'])
    height = int(video_stream['height'])
    fps = eval(video_stream['r_frame_rate'])  # 将帧率字符串转换为浮点数

    return width, height, fps

def video_demo(input_vid_path, fa, opt):
    # vid_reader = VideoReader(input_vid_path, ctx=cpu(0))
    # height, width = vid_reader[0].shape[:2]
    # fps = vid_reader.get_avg_fps()
    
    # del vid_reader

    width, height, fps = get_h_w_fps(input_vid_path)
    bitrate = opt.bitrate

    video_name = os.path.splitext(os.path.basename(input_vid_path))[0]#.split('.')[0]
    parent_dir = input_vid_path.split('.mp4')[0].split('/')[-2]
    saved_path = os.path.join(opt.store_dir, parent_dir)
    os.makedirs(saved_path, exist_ok=True)
    
    vis_saved_file = os.path.join(saved_path, "{}_{}_vis.mp4".format(video_name, opt.model_name))
    # use ffmpeg-python
    reader = (ffmpeg
              .input(input_vid_path)
              .output('pipe:', format='rawvideo', pix_fmt='rgb24', loglevel='panic')
              .run_async(pipe_stdout=True)
              )
    if opt.is_vis:
        writer_vis = (ffmpeg
                .input('pipe:', format='rawvideo', pix_fmt='rgb24',
                        s='{}x{}'.format(width, height), r=fps)
                .output(vis_saved_file, vcodec='libx264', pix_fmt='yuv420p',
                        video_bitrate=bitrate, r=fps)
                .overwrite_output()
                .run_async(pipe_stdin=True))

    k = 0
    out_jsonl_path = os.path.join(saved_path, "{}_{}.jsonl".format(video_name, opt.model_name))

    
    out_dict_list = []

    try:
        while(True):
            k += 1
            in_bytes = reader.stdout.read(width * height * 3)
            if not in_bytes:
                print("Finish reading video")
                break
            frame = np.frombuffer(in_bytes, np.uint8).reshape([height, width, 3])  # RGB
            lmk = fa.get_landmarks_from_image(frame)
            x_y_min = lmk.min(axis=0)
            x_y_max = lmk.max(axis=0)
            face_w = x_y_max[0] - x_y_min[0]
            face_h = x_y_max[1] - x_y_min[1]
            

            if lmk is not None:

                if opt.is_vis:
                    ref_lmk_vis = vis.draw_landmarks_v3((512, 512), (face_w, face_h), lmk['lmks'].astype(np.float32), normed=True)

                    lmk_vis = np.zeros_like(frame)
                    lmk_vis[y1:y1+face_h, x1:x1+face_w] = ref_lmk_vis

                # inference on a frame
                
                offset = {  'face_w': face_w,
                            'face_h': face_h,
                            'y1': y1,
                            'x1': x1,
                            }
                if opt.is_vis:
                    writer_vis.stdin.write(np.ascontiguousarray(np.clip(lmk_vis, 0, 255).astype(np.uint8)).tobytes())
                
                out_dict = {'mediapipe_lmk': json.dumps(lmk['lmks'].tolist()), 'offset': json.dumps(offset)}
                out_dict_list.append(json.dumps(out_dict))
                
                # print(k)
            else:
                if opt.is_vis:
                    lmk_vis = np.zeros_like(frame)
                    writer_vis.stdin.write(np.ascontiguousarray(np.clip(lmk_vis, 0, 255).astype(np.uint8)).tobytes())

                offset = {'face_w': width,
                            'face_h': height,
                            'y1': 0,
                            'x1': 0,
                            }

                out_dict = {'mediapipe_lmk': json.dumps(None), 'offset': json.dumps(offset)}
                out_dict_list.append(json.dumps(out_dict))
    finally:
        reader.stdout.close()
        reader.wait()

        if opt.is_vis:
            writer_vis.stdin.close()
            writer_vis.wait()

        with jsonlines.open(out_jsonl_path, mode='w') as file_jsonl:
            file_jsonl.write_all(out_dict_list)


parser = argparse.ArgumentParser()
parser.add_argument('--store_dir', default="/home/ubuntu/MyFiles/ruidi/datasets/teeth_and_mouth/batch-1/landmarks/")
parser.add_argument('--bitrate', default="5M")
parser.add_argument('--model_name', default="mediapipe")
parser.add_argument('--is_vis', default=False)
parser.add_argument("--is_local", default=False)

args = parser.parse_args()


class Worker:
    def __init__(self):
        self.fa = face_alignment.FaceAlignment(face_alignment.LandmarksType.TWO_D, flip_input=False, device="cuda", face_detector='sfd', face_detector_kwargs={'path_to_detector': '/mnt/afs/fanruidi/svd_lipsync/app_ckpts/s3fd-619a316812.pth'})
        # self.face_processor = FaceProcessor()

    def __call__(self, item):
        if args.is_local:
            vid_path = item['http_url']
            status = item.get('status', 0)
        else:
            vid_path = item['http_url'][0]
            status = item.get('status', [0])[0]

        status = float(status)
        # print(f'status: {status}')
        status = int(status)
        try:
            if status == 0:
                video_demo(vid_path, self.fa, args)
                item['status'] = [1]
            else:
                item['status'] = [status]
        except Exception as e:
            print(f"!!!!!!!!!!!!!!!!!! Error process {vid_path}")
            print('Reason:', e)
            item['status'] = [0]
        return item

# csv_file_path = "/home/ubuntu/MyFiles/projects/face_3d/data_csv/bilibili_dance_cut_V_.csv"

# csv_file_path = "/home/ubuntu/MyFiles/projects/face_3d/data_csv/UBC_Fashion_640_.csv"

# csv_file_path = "/home/ubuntu/MyFiles/projects/face_3d/data_csv/youtube_240820_cut_filter_.csv"
# csv_file_path = "/home/ubuntu/MyFiles/projects/face_3d/data_temp/youtube_240820_cut_filter_1.csv"
# csv_file_path = "/home/ubuntu/MyFiles/projects/face_3d/data_csv/youtube_240820_cut_filter_kgg_.csv"

# csv_file_path = "/home/ubuntu/MyFiles/projects/face_3d/data_csv/douyin_live_1_.csv"

# csv_file_path = "/home/ubuntu/MyFiles/projects/face_3d/data_csv/youtube_240927_h264_.csv"

# csv_file_path = "/home/ubuntu/MyFiles/projects/face_3d/data_csv/youtube_h264_.csv"

# csv_file_path = "/home/ubuntu/MyFiles/projects/face_3d/data_csv/douyin_.csv"

# csv_file_path = "/home/ubuntu/MyFiles/projects/face_3d/data_csv/bilibili_dance_cut_V_.csv"

# csv_file_path = "/home/ubuntu/MyFiles/projects/face_3d/data_csv/youtube240827_dance_cut_kgg_.csv"

# csv_file_path = "/home/ubuntu/MyFiles/projects/face_3d/data_temp/youtube240827_dance_cut_kgg_.csv"
csv_file_path = "/home/ubuntu/MyFiles/ruidi/ClipValidation/csv/teeth_and_mouth.csv"

if args.is_local:
    samples = list(csv.DictReader(open(csv_file_path, "r", encoding="utf-8-sig")))

    worker = Worker()

    for item in samples:
        worker(item)
        

else:
    samples = ray.data.read_csv(csv_file_path)

    predictions = samples.map_batches(
        Worker,
        num_gpus=0.5,
        batch_size=1,
        concurrency=14,
    )

    predictions.write_csv("/home/ubuntu/MyFiles/ruidi/log/teeth_and_mouth/landmarks/")



