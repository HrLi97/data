
import argparse
import os

import os.path as path
import json
import mmcv
import jsonlines
import cv2
import ffmpeg
from rtmlib import Wholebody, draw_skeleton, PoseTracker
import numpy as np
import ffmpeg
import ray
import csv

def load_model():

    device = 'cuda'
    backend = 'onnxruntime'  # opencv, onnxruntime
    openpose_skeleton = True
    
    # wholebody = PoseTracker(
    #     Wholebody,
    #     det_frequency=7,
    #     to_openpose=openpose_skeleton,
    #     mode='performance',  # balanced, performance, lightweight
    #     backend=backend,
    #     tracking=False,
    #     device=device)
    
    wholebody = Wholebody(
        to_openpose=openpose_skeleton,
        mode="performance",
        backend=backend,
        device=device
    )

    
    return wholebody

def pose_to_bbox(keypoints: np.ndarray, expansion: float = 1.25) -> np.ndarray:
    """Get bounding box from keypoints.

    Args:
        keypoints (np.ndarray): Keypoints of person.
        expansion (float): Expansion ratio of bounding box.

    Returns:
        np.ndarray: Bounding box of person.
    """
    x = keypoints[:, 0]
    y = keypoints[:, 1]
    bbox = np.array([x.min(), y.min(), x.max(), y.max()])
    center = np.array([bbox[0] + bbox[2], bbox[1] + bbox[3]]) / 2
    bbox = np.concatenate([
        center - (center - bbox[:2]) * expansion,
        center + (bbox[2:] - center) * expansion
    ])
    return bbox

def get_video_dimensions(video_path):
    probe = ffmpeg.probe(video_path)
    video_streams = [stream for stream in probe['streams'] if stream['codec_type'] == 'video']
    if len(video_streams) > 0:
        width = video_streams[0]['width']
        height = video_streams[0]['height']
        return width, height
    else:
        raise ValueError("No video stream found in the file")

# def get_h_w_fps(vid_path):
#     probe = ffmpeg.probe(vid_path)
#     video_stream = next((stream for stream in probe['streams'] if stream['codec_type'] == 'video'), None)

#     # 提取宽度、高度和帧率
#     assert video_stream is not None, "未找到视频流"
#     width = int(video_stream['width'])
#     height = int(video_stream['height'])
#     fps = eval(video_stream['r_frame_rate'])  # 将帧率字符串转换为浮点数

#     return width, height, fps

def video_demo(input_video, pose_model, opt):
    # pose_model.reset()
    vid_reader = mmcv.VideoReader(input_video)
    fps = vid_reader.fps
    print(fps)
    # img = mmcv.imread(input_img)
    height, width = vid_reader[0].shape[:2]
    # height, width = img.shape[:2]
    # width, height = get_video_dimensions(input_video)

    video_name = path.basename(input_video).split('.')[0]
    parent_dir = input_video.split('.mp4')[0].split('/')[-2]
    # img_name = path.basename(input_img).split('.')[0]
    # parent_dir = input_img.split('.jpg')[0].split('/')[-2]
    saved_path = os.path.join(opt.save_path, parent_dir)
    os.makedirs(saved_path, exist_ok=True)

    # print('======== video_name: ', video_name)
    # out_jsonl_path = path.join(saved_path, '{}_{}.jsonl'.format(video_name, opt.model_arch))
    print('======== video_name: ', video_name)
    out_jsonl_path = path.join(saved_path, '{}_{}.jsonl'.format(video_name, opt.model_arch))
    save_mp4_file = path.join(saved_path, '{}_vis.mp4'.format(video_name, opt.model_arch))

    # use python-ffmpeg
    writer = (ffmpeg
              .input('pipe:', format='rawvideo', pix_fmt='rgb24',
                     s='{}x{}'.format(width, height), r=fps)
              .output(save_mp4_file, vcodec='libx264', pix_fmt='yuv420p',
                      video_bitrate="1M", r=fps)
              .overwrite_output()
              .run_async(pipe_stdin=True))

    out_dict_list = []
    
    for i in range(len(vid_reader)):
        # the video reader will handle seeking and skipping in the most efficient manner
        frame = vid_reader[i]  # bgr
        # img_show = frame.copy()
        # inference on a frame
        keypoints, scores = pose_model(frame)
        keypoint, score = keypoints[0:1], scores[0:1]
    
        # img_show = draw_skeleton(img_show,
        #             keypoint,
        #             score,
        #             openpose_skeleton=True,
        #             kpt_thr=3)

        
        # writer.stdin.write(np.ascontiguousarray(img_show[:, :, ::-1]).tobytes())
        
        out_dict = dict(video_name=video_name, H=height, W=width, frame_idx=i, keypoint=keypoint.tolist(), score=score.tolist())
        out_dict_list.append(json.dumps(out_dict))
    # keypoints, scores = pose_model(img)
    # keypoint, score = keypoints[0:1], scores[0:1]
    # img_show = img.copy()
    # img_show = draw_skeleton(img_show,
    #     keypoint,
    #     score,
    #     openpose_skeleton=True,
    #     kpt_thr=3)
    # ret = cv2.imwrite(os.path.join(saved_path, '{}_{}.jpg'.format(img_name, opt.model_arch)), img_show)
    # out_dict = dict(img_name=img_name, H=height, W=width, keypoint=keypoint.tolist(), score=score.tolist())
    # out_dict_list.append(json.dumps(out_dict))

    with jsonlines.open(out_jsonl_path, mode="w") as file_jsonl:
        
        file_jsonl.write_all(out_dict_list)
        
    # writer.stdin.close()
    # writer.wait()


parser = argparse.ArgumentParser(description='pose estimation')
# parser.add_argument('--save_path', default='/home/ubuntu/MyFiles/HDTF/face/')

# parser.add_argument('--save_path', default='/home/ubuntu/MyFiles/celebv-text/pose/')
# parser.add_argument("--save_path", default="/home/ubuntu/MyFiles/datasets/douyin_live_2/pose/")
# parser.add_argument("--save_path", default="/home/ubuntu/MyFiles/datasets/bilibili_music_4/pose/")
# parser.add_argument("--save_path", default="/home/ubuntu/MyFiles/datasets/douyin_live_4/pose/")

# parser.add_argument("--save_path", default="/home/ubuntu/MyFiles/datasets/douyin_live_5/pose/")

# parser.add_argument("--save_path", default="/home/ubuntu/MyFiles/datasets/record20250101/pose")
# parser.add_argument("--save_path", default="/home/ubuntu/MyFiles/datasets/record20250102/pose")
# parser.add_argument("--save_path", default="/home/ubuntu/MyFiles/datasets/douyin_live_6/pose")
# parser.add_argument("--save_path", default="/home/ubuntu/MyFiles/datasets/douyin_live_7/pose")

# parser.add_argument("--save_path", default="/home/ubuntu/MyFiles/datasets/record20250102_part2/pose")
parser.add_argument("--save_path", default="/home/ubuntu/MyFiles/ruidi/syncnet_python/test_cartoon")


parser.add_argument('--model_arch', default='wholebody')
parser.add_argument('--is_local', type=bool, default=True)
opt = parser.parse_args()


class Predictor:
    def __init__(self):
        self.wholebody = load_model()
        

    def __call__(self, item):
        if opt.is_local:
            vid_path = item['http_url']
            # img_path = item['img_path']
        else:
            vid_path = item['http_url'][0]

        try:
            video_demo(vid_path, self.wholebody, opt)
            # video_demo(img_path, self.wholebody, opt)
            item['status'] = [1]
        except Exception as e:
            print(f"!!!!!!!!!!!! Error process {vid_path}")
            print('Reason:', e)
            item['status'] = [0]

        return item



# csv_file_path = "/home/ubuntu/MyFiles/projects/audio_feat/bilibili_music_music_meta.csv"
# csv_file_path = "/home/ubuntu/MyFiles/projects/TalkingHead/HDTF_.csv"
# csv_file_path = "/home/ubuntu/MyFiles/projects/audio_feat/vfhq_audio_1102.csv"
# csv_file_path = "/home/ubuntu/MyFiles/projects/TalkingHead/youtube_talk_train.csv"

# csv_file_path = "/home/ubuntu/MyFiles/projects/TalkingHead/bilibili_music_3_train.csv"

# csv_file_path = "/home/ubuntu/MyFiles/projects/TalkingHead/bilibili_music_4_1125.csv"
# csv_file_path = "/home/ubuntu/MyFiles/projects/TalkingHead/celebv_text_vid.csv"

# csv_file_path = "/home/ubuntu/MyFiles/projects/TalkingHead/rtmlib/CelebVtest_speaker_split.csv"
# csv_file_path = "/home/ubuntu/MyFiles/projects/audio_feat/douyin_live_1_audio_meta.csv"
# csv_file_path = "/home/ubuntu/MyFiles/projects/TalkingHead/douyin_live_2_train.csv"


# csv_file_path = "/home/ubuntu/MyFiles/projects/audio_feat/bilibili_music_4_audio_meta.csv"
# csv_file_path = "/home/ubuntu/MyFiles/projects/TalkingHead/bilibili_music_4_extra.csv"

# csv_file_path = "/home/ubuntu/MyFiles/projects/TalkingHead/douyin_live_3_train.csv"

# csv_file_path = "/home/ubuntu/MyFiles/projects/TalkingHead/douyin_live_4_train.csv"

# csv_file_path = "/home/ubuntu/MyFiles/projects/TalkingHead/douyin_live_5_train.csv"

# csv_file_path = "/home/ubuntu/MyFiles/projects/TalkingHead/record20250101_train.csv"
# csv_file_path = "/home/ubuntu/MyFiles/projects/TalkingHead/record20250102_train.csv"

# csv_file_path = "/home/ubuntu/MyFiles/projects/TalkingHead/douyin_live_6_train.csv"

# csv_file_path = "/home/ubuntu/MyFiles/projects/TalkingHead/douyin_live_7_train.csv"

# csv_file_path = "/home/ubuntu/MyFiles/projects/TalkingHead/record20250102_part2_train.csv"

csv_file_path = "/home/ubuntu/MyFiles/ruidi/csv/lipsync_test.csv"

import pandas as pd


if opt.is_local:

    df = pd.read_csv(csv_file_path)
    pred = Predictor()

    for index, item in df.iterrows():
        # if item['status'] == "1":
            # continue
        # else:
        pred(item)
else:
    samples = ray.data.read_csv(csv_file_path)

    predictions = samples.map_batches(
        Predictor,
        num_gpus=0.5,
        batch_size=1,
        concurrency=46,
    )

    predictions.write_csv("/home/ubuntu/MyFiles/ruidi/log/teeth_and_mouth/batch-2/landmarks/")
