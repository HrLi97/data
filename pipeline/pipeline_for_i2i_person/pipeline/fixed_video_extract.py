### 这是从视频中去获得有效的训练数据对，包括图片完整的描述，和persons>2的mask图片，和原图

### 首先检查视频的分辨率，分段(5s)提取一张图片，为了防止复制粘贴，从最后的1s提取ref imgs 然后要校验人脸是否一致

import ffmpeg
import json
from os import stat
import os
import shutil
import subprocess
from typing import Tuple
import argparse
import csv
import torch
from decord import VideoReader, cpu, gpu
import ray
from PIL import Image
import sys
import supervision as sv
sys.path.append("/mnt/cfs/shanhai/lihaoran/project/code")
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
from utils.detect_body import *
import pycocotools.mask as mask_util
import logging
# from accelerate import PartialState
from utils.detect_subtitles import detect_subtitles
# sys.path.insert(0, "/home/ubuntu/Grounded-SAM-2")
# sys.path.insert(0, "/home/ubuntu/Grounded-SAM-2/grounding_dino")
from retinaface import RetinaFace
import groundingdino.datasets.transforms as T
from mmdet.apis import init_detector, inference_detector
from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor
from qwen_vl_utils import process_vision_info
import cv2
# from mmdeploy_python import Detector
# GROUNDING_DINO_CONFIG = "/home/ubuntu/MyFiles/haoran/code/Data_process_talking/Grounded-SAM-2-main/grounding_dino/groundingdino/config/GroundingDINO_SwinT_OGC.py"
# GROUNDING_DINO_CHECKPOINT = "/home/ubuntu/MyFiles/haoran/code/Data_process_talking/Grounded-SAM-2-main/gdino_checkpoints/groundingdino_swint_ogc.pth"
BOX_THRESHOLD_HAND = 0.35
BOX_THRESHOLD = 0.45
TEXT_THRESHOLD = 0.4
PERSON_CONFIDENCE = 0.5
SAVE_VISUAL_PATH = "/home/ubuntu/MyFiles/haoran/code/Data_process_talking/pipeline_for_i2i_person/test/0603_out"
BODY_AREA_THRESH = 0.09
BODY_AREA_THRESH_2 = 0.0009
MIN_VIDEO_FRAME = 81
import easyocr
reader = easyocr.Reader(['ch_sim','en'],gpu=True)

def get_stream_times(path, threshold=0.1):
    cmd = [
        "ffprobe", "-v", "error",
        "-show_entries", "stream=index,codec_type,start_time,duration",
        "-of", "json", path
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
    info = json.loads(proc.stdout)
    print(info,"infoinfoinfoinfoinfo")
    # 分离视频和音频流
    vid = [s for s in info["streams"] if s.get("codec_type") == "video"]
    aud = [s for s in info["streams"] if s.get("codec_type") == "audio"]

    if not vid or not aud:
        return False, info
    
    v0 = vid[0]
    a0 = aud[0]
    v_start = float(v0.get("start_time", 0.000))
    a_start = float(a0.get("start_time", 0.000))
    v_dur   = float(v0.get("duration", 0.000))
    a_dur   = float(a0.get("duration", 0.000))
    
    # 判断起始时间与时长是否都在阈值以内
    start_ok = abs(v_start - a_start) <= threshold
    dur_ok   = abs(v_dur - a_dur  ) <= threshold
    return (start_ok and dur_ok), {
        "video_start": v_start, "audio_start": a_start,
        "video_duration": v_dur, "audio_duration": a_dur
    }

def load_image(image_rgb) -> Tuple[np.array, torch.Tensor]:
    transform = T.Compose(
        [
            T.RandomResize([800], max_size=1333),
            T.ToTensor(),
            T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ]
    )
    image_source = Image.fromarray(image_rgb)
    image_transformed, _ = transform(image_source, None)
    return image_transformed

def calculate_IOU(box1, box2):
    '''
    计算两个框之间的IOU
    :param box1: 其中一个box (1,1,1,1) 或者 [[37.0, 184.0], [138.0, 184.0], [138.0, 202.0], [37.0, 202.0]]
    :return: IOU
    '''
    
    if isinstance(box1[0], list):  # 检查是否是点列表
        x_coords = [point[0] for point in box1]
        y_coords = [point[1] for point in box1]
        box1 = [min(x_coords), min(y_coords), max(x_coords), max(y_coords)]

    if isinstance(box2, str):
        box2 = json.loads(box2)

    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])

    intersection = max(0, x2 - x1) * max(0, y2 - y1)
    area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
    area2 = (box2[2] - box2[0]) * (box2[3] - box2[1])
    union = area1 + area2 - intersection

    return intersection / union if union > 0 else 0

def read_video_with_decord(video_path, use_gpu=True):
    device = gpu(0) if use_gpu else cpu(0)
    vr = VideoReader(video_path, ctx=device)
    frame = vr[0]
    if hasattr(frame, "asnumpy"):
        frame = frame.asnumpy()
    elif hasattr(frame, "numpy"):
        frame = frame.numpy()
    height, width = frame.shape[:2]
    total_frame = len(vr)
    return vr,total_frame,height,width

def calculate_IOU_for_handthins(box1, box2):
    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])

    # 计算交集面积
    intersection = max(0, x2 - x1) * max(0, y2 - y1)

    # 计算两个框的面积
    area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
    area2 = (box2[2] - box2[0]) * (box2[3] - box2[1])

    # 计算并集面积
    union = area1 + area2 - intersection

    return intersection / union if union > 0 else 0

def convert_polygon_to_bbox(polygon):
    x_coords = [point[0] for point in polygon]
    y_coords = [point[1] for point in polygon]
    return [min(x_coords), min(y_coords), max(x_coords), max(y_coords)]


def cal_max_bbox(bboxes):

    if not bboxes:
        return None
    # 初始化最大包围框的边界
    x_min, y_min, x_max, y_max = float('inf'), float('inf'), float('-inf'), float('-inf')

    # 遍历每个边界框，更新最大包围框的边界
    for bbox in bboxes:
        x_min = min(x_min, bbox[0])
        y_min = min(y_min, bbox[1])
        x_max = max(x_max, bbox[2])
        y_max = max(y_max, bbox[3])

    return [x_min, y_min, x_max, y_max]

def restore_to_original_resolution(resized_bbox, resize_scale_x, resize_scale_y):
    x_min, y_min, x_max, y_max = resized_bbox
    original_bbox = [
        int(x_min / resize_scale_x),
        int(y_min / resize_scale_y),
        int(x_max / resize_scale_x),
        int(y_max / resize_scale_y),
    ]
    return original_bbox

def iou(boxA, boxB):

    xA = max(boxA[0], boxB[0])
    yA = max(boxA[1], boxB[1])
    xB = min(boxA[2], boxB[2])
    yB = min(boxA[3], boxB[3])
    interW = max(0, xB - xA)
    interH = max(0, yB - yA)
    interArea = interW * interH

    boxAArea = (boxA[2] - boxA[0]) * (boxA[3] - boxA[1])
    boxBArea = (boxB[2] - boxB[0]) * (boxB[3] - boxB[1])
    unionArea = boxAArea + boxBArea - interArea
    if unionArea <= 0:
        return 0.0
    return interArea / unionArea

def filter_person_by_face(frame, person_box, iou_area_thresh=0.1):
    x1, y1, x2, y2 = person_box
    body_w = x2 - x1
    body_h = y2 - y1
    if body_w <= 0 or body_h <= 0:
        return False, 0.0, []
    body_area = body_w * body_h
    bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)

    H, W = bgr.shape[:2]
    x1_clamped = max(0, min(x1, W-1))
    x2_clamped = max(0, min(x2, W))
    y1_clamped = max(0, min(y1, H-1))
    y2_clamped = max(0, min(y2, H))
    if x2_clamped <= x1_clamped or y2_clamped <= y1_clamped:
        return False, 0.0, []

    roi_single = bgr[y1_clamped:y2_clamped, x1_clamped:x2_clamped]

    faces = RetinaFace.detect_faces(roi_single)
    if not faces:
        return False, 0.0, []

    # 5. 在多个检测到的人脸里选一个“score”最高的
    best_key, best_val = max(faces.items(), key=lambda kv: kv[1].get("score", 0.0))
    best_score = best_val.get("score", 0.0)
    fx1_rel, fy1_rel, fx2_rel, fy2_rel = best_val["facial_area"]  # 相对 ROI 的坐标

    # 6. 计算“相对 ROI 的人脸面积”并映射到原图坐标
    face_w = fx2_rel - fx1_rel
    face_h = fy2_rel - fy1_rel
    if face_w <= 0 or face_h <= 0:
        return False, 0.0, []
    face_area = face_w * face_h

    # 7. 判断人脸占身体比例是否达标
    if face_area / float(body_area) < iou_area_thresh:
        # 若未通过阈值，也可以保存“未通过”时的对比图
        # cv2.imwrite("/path/to/log/body_no.jpg",    bgr[y1:y2, x1:x2])
        # cv2.imwrite("/path/to/log/face_no.jpg",    roi_single[fy1_rel:fy2_rel, fx1_rel:fx2_rel])
        return False, 0.0, []

    # 8. 到此说明“人脸通过阈值”，计算“最佳人脸”的绝对坐标
    abs_fx1 = int(fx1_rel + x1_clamped)
    abs_fy1 = int(fy1_rel + y1_clamped)
    abs_fx2 = int(fx2_rel + x1_clamped)
    abs_fy2 = int(fy2_rel + y1_clamped)

    best_face_box = [abs_fx1, abs_fy1, abs_fx2, abs_fy2]

    cv2.imwrite("/home/ubuntu/MyFiles/haoran/code/Data_process_talking/pipeline_for_i2i_person/test/face/body_ok.jpg",    bgr[y1:y2, x1:x2])
    cv2.imwrite("/home/ubuntu/MyFiles/haoran/code/Data_process_talking/pipeline_for_i2i_person/test/face/face_ok.jpg",    roi_single[fy1_rel:fy2_rel, fx1_rel:fx2_rel])

    return True, best_score, best_face_box

def visualize_bboxes_on_image(frame, base_msg, output_path=None):

    vis = frame.copy()

    body_list = base_msg.get('body_list', [])
    face_list = base_msg.get('face_boxes', [])
    frame_idx = base_msg.get('frame_begin', None)

    body_color = (255, 0, 0)
    face_color = (0, 255, 0)
    thickness = 2  # 框线宽度

    # 4. 画出所有“身体框”
    for box in body_list:
        x1, y1, x2, y2 = box
        cv2.rectangle(vis, (x1, y1), (x2, y2), body_color, thickness)
        cv2.putText(vis, "Body", (x1, y1 - 8),
                    fontFace=cv2.FONT_HERSHEY_SIMPLEX,
                    fontScale=0.5, color=body_color, thickness=1,
                    lineType=cv2.LINE_AA)

    for box in face_list:
        fx1, fy1, fx2, fy2 = box
        cv2.rectangle(vis, (fx1, fy1), (fx2, fy2), face_color, thickness)
        # 可选：标注“Face”
        cv2.putText(vis, "Face", (fx1, fy1 - 8),
                    fontFace=cv2.FONT_HERSHEY_SIMPLEX,
                    fontScale=0.5, color=face_color, thickness=1,
                    lineType=cv2.LINE_AA)

    if output_path is not None:
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        cv2.imwrite(output_path, vis)
        print(f"可视化结果已保存到：{output_path}")

    return vis


def process_item_person(
    frame,            
    saved_vid_root,  
    grounding_model,  
    image_predictor,
    base_msg,
    video_path   
):
    # 构造路径
    base_name = os.path.basename(video_path).split('.')[0]
    root_path = os.path.join(opt.output_dir_root, base_name)
    os.makedirs(root_path, exist_ok=True)

    body_list = base_msg.get('body_list', [])
    face_list = base_msg.get('face_boxes', [])

    combined_boxes = []
    combined_boxes.extend(body_list)
    combined_boxes.extend(face_list)

    if len(combined_boxes) == 0:
        return {}, np.zeros((0, 4), dtype=np.float32)

    input_boxes = np.array(combined_boxes, dtype=np.float32)  # (N, 4)

    if hasattr(frame, "asnumpy"):
        image_source = frame.asnumpy()
    elif hasattr(frame, "numpy"):
        image_source = frame.numpy()
    else:
        image_source = frame  # 已经是 ndarray

    output_dir = "/home/ubuntu/MyFiles/haoran/code/Data_process_talking/pipeline_for_i2i_person/test/face"
    os.makedirs(output_dir, exist_ok=True)
    output_path = os.path.join(output_dir, f"vis_bboxes_frame{111}.png")

    # 对所有框进行可视化
    vis_img = visualize_bboxes_on_image(image_source, base_msg, output_path=output_path)

    image_predictor.set_image(image_source)
    masks, scores, logits = image_predictor.predict(
        box=input_boxes,
        multimask_output=False,
    )
    masks_np = masks  

    mask_dict = {}
    file_dict = {}
    frame_idx = base_msg.get('frame_begin', 0)
    num_bodies = len(body_list)
    H, W = image_source.shape[0], image_source.shape[1]
    face_counter = 0
    body_counter = 0

    for idx in range(masks_np.shape[0]):
        obj_id = idx + 1

        if idx < num_bodies:
            prefix = "body"
            body_counter += 1
            ref_id = body_counter
        else:
            prefix = "face"
            face_counter += 1
            ref_id = face_counter

        mask_raw = masks_np[idx] 
        mask_bin = mask_raw.squeeze(0)  # 现在形状为 (H, W)

        mask_bin = (mask_bin > 0).astype(np.uint8)
        mask_dict[obj_id] = mask_bin

        # 获得bbox的边界 比较大小
        x1, y1, x2, y2 = combined_boxes[idx]
        x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
        subimg = image_source[y1:y2, x1:x2]
        submask = mask_bin[y1:y2, x1:x2]

        white_bg = np.ones((y2-y1, x2-x1, 3), dtype=np.uint8) * 255

        submask_3ch = np.stack([submask]*3, axis=-1)  
        white_bg[submask_3ch == 1] = subimg[submask_3ch == 1]

        white_bg_bgr = cv2.cvtColor(white_bg, cv2.COLOR_RGB2BGR)

        filename = os.path.join(root_path, f"ref_{ref_id}_frame{frame_idx}_{prefix}.png")
        cv2.imwrite(filename, white_bg_bgr)

        file_dict[obj_id] = filename

        # mask_3ch = np.stack([mask_bin]*3, axis=-1)  # (H, W, 3)
        # masked_img = image_source * mask_3ch
        # 可视化 都是需要保存的 白色背景 画幅先处理好 以bbox往外一点的框为大小 三张图orig ref1 ref2 还要做一下标记
        # filename = os.path.join(saved_vid_root,f"masked_obj{obj_id}_frame{frame_idx}.png")
        # cv2.imwrite(filename, masked_img)
        # 在这里保存每个mask 返回路径  opt.output_dir_root  如何给caption？


    return file_dict,frame_idx,root_path


def filter_person_by_area(person_boxes, frame_width, frame_height, area_ratio_thresh=0.3):
    valid = []
    frame_area = frame_width * frame_height
    x1, y1, x2, y2 = person_boxes
    box_area = max(0, x2 - x1) * max(0, y2 - y1)
    if box_area / frame_area >= area_ratio_thresh:
        valid.append((x1, y1, x2, y2))
    print(valid,"validvalidvalidvalidvalidvalidvalidvalidvalidv")
    return valid


def detect_top_black_border(frame, black_threshold=10):

    h, w, _ = frame.shape
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    top = 0
    for i in range(h):
        # 判断本行是否全黑（黑色阈值可调）
        if not np.all(gray[i] < black_threshold):
            top = i
            break
        
    bottom = h - 1
    for i in range(h - 1, -1, -1):
        if not np.all(gray[i] < black_threshold):
            bottom = i
            break

    return top,bottom

def extract_subtitle(video_path, opt):
    # 将视频分段检测，150帧为一段，看能分几段，区最后不足的未做ref img的提取视频段，还需要对150帧里面的视频画面质量进行检测一下，用最好的DSL-FIQA

    segment_size = 100  # 每段100帧
    results = [] 
    min_height_after_crop = 1080 # 最小裁剪高度
    crop_flag = False

    try:
        vr, total_frame, height, width = read_video_with_decord(video_path, use_gpu=False)
        logging.info(f"Processing video: {video_path}, width: {width}, height: {height}")
        if width < 1920 or height < 1080:
            return results
        fps = vr.get_avg_fps()
        video_duration = total_frame / fps
    except Exception as e:
        print(f" Error loading video {video_path}: {e}")
        return results
    
    n_full_segments = total_frame // segment_size
    if n_full_segments == 0:
        return results
    
    overall_max_y = 9999  # 字幕的最大值
    first_step_flag = True
    top_borders = []
    bottom_borders = []
    # try :

    for seg_idx in range(n_full_segments):

        start_idx = seg_idx * segment_size
        end_idx = start_idx + segment_size

        top_borders = []
        bottom_borders = []
        overall_max_y = 9999
        first_step_flag = True

        # 批量读取视频帧
        frame_indices = list(range(start_idx, end_idx))
        batch = vr.get_batch(frame_indices).asnumpy() 

        # 检测每一帧的黑边和字幕
        for frame_idx, frame in zip(frame_indices, batch):

            # 黑边检测
            top, bottom = detect_top_black_border(frame)
            top_borders.append(top)
            bottom_borders.append(bottom)

            # 字幕检测+裁剪视频
            y_start = int(height * 0.60)
            sub_roi = frame[y_start:height, :]
            cv2.imwrite("/home/ubuntu/MyFiles/haoran/code/Data_process_talking/pipeline_for_V2V_editor/data/test/data/111.jpg", sub_roi)
            subtitle_boxes_rel, _ = detect_subtitles(sub_roi, sub_roi.shape[0], 1)
            if subtitle_boxes_rel:
                for sbox in subtitle_boxes_rel:
                    ys = [y + y_start for _, y in sbox]
                    overall_max_y = min(overall_max_y, min(ys))

        # 计算这一段的裁剪上下边界
        final_bottom = min(bottom_borders)
        final_top = max(top_borders)
        need_crop_top = final_top > 10
        need_crop_bottom = final_bottom < height - 10 or overall_max_y != 9999

        if overall_max_y != 9999:
            final_bottom = min(final_bottom, overall_max_y + 1)

        # 裁剪区域：从 y=crop_y 开始，高度 crop_h
        crop_y = final_top if need_crop_top else 0
        lower = (min(overall_max_y, final_bottom) + 1 if overall_max_y != 9999 else final_bottom + 1)
        crop_h = lower - crop_y
        crop_h = max(1, crop_h)

        # 这里需要对时间也进行裁剪
        if crop_h >= min_height_after_crop:

            # 构造子段时长与起始时间：可以用 ffmpeg 的 -ss/-t，或者直接 crop 整个视频后再 trim
            dirname, filename = os.path.split(video_path)
            name, ext = os.path.splitext(filename)
            seg_crop_path = os.path.join(dirname, f"{name}_seg{seg_idx:03d}_crop{ext}")

            # if os.path.exists(seg_crop_path):
            #     crop_flag = False
            #     results.append((seg_idx, start_idx, end_idx - 1, crop_y, crop_h, seg_crop_path, crop_flag))
            #     return results

            cmd = [
                "ffmpeg",
                "-i", video_path,
                # 裁剪：crop=width:crop_h:x:crop_y
                "-vf", f"crop={width}:{crop_h}:0:{crop_y}",
                # 接着抠出子段时间段。计算子段的起始秒与时长：
                "-ss", f"{start_idx / vr.get_avg_fps():.3f}",
                "-t", f"{segment_size / vr.get_avg_fps():.3f}",
                # "-c:v", "libx264", "-c:a", "aac",
                "-y",
                seg_crop_path
            ]
            subprocess.run(cmd, check=True)
            crop_flag = True
            results.append((seg_idx, start_idx, end_idx - 1, crop_y, crop_h, seg_crop_path,crop_flag))

        else:
            # 这一段不做裁剪，直接返回 None 表示“该段不可用”
            results.append((seg_idx, start_idx, end_idx - 1, crop_y, crop_h, None,crop_flag))
        
    return results

# def sam2_vaild_frame(result, opt, model_yolo,grounding_model, image_predictor, video_predictor)
# def sam2_vaild_frame(result, opt, model_yolo,grounding_model, image_predictor, video_predictor, mmdet_model, qwen_processor, qwen_model):
def sam2_vaild_frame(result, opt, mmdet_model, qwen_processor, qwen_model):

    #这里是需要进行单帧的脸部质量检测，人体mask的提取  质量检测暂定，使用sam2中最高的得分 
    #这里改成直接使用qwen来判断框，然后裁
    print(result,"resultresultresultresultresultresultresultresult")

    video_path = result[-2]
    print(video_path,"video_pathvideo_pathvideo_pathvideo_pathvideo_pathvideo_pathvideo_path")

    try:
        vr, total_frame, height, width = read_video_with_decord(video_path, use_gpu=False)
        # 检测视频的音频和视频
        if width < 1920 or height < 1080:
            return None
        fps = vr.get_avg_fps()  # 获取视频帧率
        video_duration = total_frame / fps  # 计算视频时长（秒）
    except Exception as e:
        logging.error(f"Error loading video {video_path}: {e}")
        return
    
    # 这里需要进行多人检测，单人就不要了，多人需要同时提取-----ref img的提取过程
    find_body = False
    base_msg = {}
    best_score = 0.0
    best_frame_idx = None
    best_frame_data = None

    for frame_idx in range(total_frame):
        frame = vr[frame_idx]
        if hasattr(frame, "asnumpy"):
            frame = frame.asnumpy()
        elif hasattr(frame, "numpy"):
            frame = frame.numpy()
        person_boxes = detect_person_mmdet(frame, inference_detector, mmdet_model, score_thr=0.5)
        # person_boxes = Detector(model_path=opt.det_checkpoint, device="cuda")

        # 这里可以进行手动的人体框扩展
        expand_top_ratio = 0.0
        expand_bot_ratio = 0.0
        H, W = frame.shape[:2]

        expanded_person_boxes = []
        for x1, y1, x2, y2 in person_boxes:
            box_h = y2 - y1
            delta_top = int(box_h * expand_top_ratio)
            delta_bot = int(box_h * expand_bot_ratio)
            y1_new = max(0, y1 - delta_top)
            y2_new = min(H, y2 + delta_bot)
            x1_new = x1
            x2_new = x2

            expanded_person_boxes.append([x1_new, y1_new, x2_new, y2_new])

        # detected_objects = extract_bbox_yolo_1(frame, model_yolo, frame_idx, True, "/home/ubuntu/MyFiles/haoran/code/Data_process_talking/pipeline_for_i2i_person/test/video/face")
        # person_boxes = [obj["bbox"] for obj in detected_objects if obj["class_name"] == "person"]

        person_len = len(person_boxes)
        if person_len >= 2 and not find_body:

            current_valid_bodies = []
            current_face_boxes = []
            current_face_scores = []
            frame_score = 0.0

            for person_box in expanded_person_boxes:
                # a) 在 person_box 区域内做人脸检测
                faces_in_person, best_score, best_face_box = filter_person_by_face(frame, person_box,iou_area_thresh=0.01)

                if not faces_in_person:
                    continue

                overlap = False
                for existing_face in current_face_boxes:
                    if iou(best_face_box, existing_face) > 0.5:
                        overlap = True
                        break
                if overlap:
                    continue

                # b) 判断身形框面积是否大于阈值
                if filter_person_by_area(person_box, width, height, BODY_AREA_THRESH_2):
                    current_valid_bodies.append(person_box)
                    current_face_boxes.append(best_face_box)
                    current_face_scores.append(best_score)
                    frame_score += best_score

            # 4. 如果至少有一个身形框通过了面积阈值，就把整批信息存入 base_msg，并退出后续检测
            if len(current_valid_bodies) >=2 and len(current_face_boxes) >=2:
                if frame_score > best_score:
                    best_score = frame_score
                    best_frame_idx = frame_idx
                    best_frame_data = {
                        'body_list': current_valid_bodies.copy(),
                        'face_boxes': current_face_boxes.copy(),
                        'face_scores': current_face_scores.copy()
                    }

    if best_frame_data is not None:
        print("最优帧 idx =", best_frame_idx, "，对应累加分数 =", best_score)
        base_msg['body_list'] = best_frame_data['body_list']
        base_msg['face_boxes'] = best_frame_data['face_boxes']
        base_msg['face_scores'] = best_frame_data['face_scores']
        base_msg['frame_begin'] = best_frame_idx
        find_body = True

    # 这里已经是双人场景了 有两个list 包含了不同人的人体框
    if best_frame_data:
        # for i in range(len(base_msg['body_list'])):
        #     frame_start = base_msg['frame_begin']
        #     print(frame_start,"frame_startframe_startframe_startframe_start")

        frame_start = base_msg['frame_begin']
        num_body_list = len(base_msg['body_list'])
        # 这里我只需要单帧的算法来将人物mask出来 ，当然， 为了保证不复制粘贴，我可以取第二best 切相差10帧 的帧作为gt 最好的作为ref 100帧内
        # 这里我不要了，也不需要从mask来提取了

        reslut = Caption(vr[frame_start], qwen_processor, qwen_model, base_msg)
        # file_dict,frame_idx,root_path = process_item_person(vr[frame_start], SAVE_VISUAL_PATH, grounding_model, image_predictor,base_msg,video_path)
        # 再保存当前帧和10帧开外的帧
        # 保存当前帧
        frame_now = vr[frame_idx]
        frame_now = frame_now.asnumpy()
        frame_now = cv2.cvtColor(frame_now, cv2.COLOR_RGB2BGR)
        frame_save_path = os.path.join(root_path, f"orig_frame{frame_idx}.png")
        cv2.imwrite(frame_save_path, frame_now)

        # 保存+-十帧的的原图
        distant_idx = frame_idx + 10
        if distant_idx >= len(vr):
            distant_idx = frame_idx - 10
        frame10 = vr[distant_idx]
        frame10_np = frame10.asnumpy()

        frame10_np = cv2.cvtColor(frame10_np, cv2.COLOR_RGB2BGR)
        frame10_save_path = os.path.join(root_path, f"orig_frame{distant_idx}_10.png")
        cv2.imwrite(frame10_save_path, frame10_np)

        # 将所有路径进行整合
        save_csv(num_body_list,file_dict,frame_save_path,frame10_save_path)
        
def Caption(frame,processor,model,base_msg):
    input_images = []
    placeholders = []

    body_list = base_msg["body_list"]

    placeholders.append({
        "type": "image",
        "image": frame
    }) 
        
    question = (
        "You are an expert in image understanding. "
        f"I will give you several lists {body_list}, with each character representing a placeholder. "
        "The meaning of a placeholder is to replace pronouns in the description, such as people, women, men, etc., "
        "with <img><|image_id|></img>. id represents the order in the list. "
        "The output should be concise and accurate, describing only the main content without various symbols. "
        "The reference template for outputting content is as follows: "
        "Two women walk in the park. The woman on the right is from <img><|image_1|></img>. The woman on the left is from <img><|image_2|></img>."
    )

    question1 = (
        "You are an expert in image understanding. "
        f"I will give you several lists {body_list}, with each character representing a placeholder. "
        "The meaning of a placeholder is to replace pronouns in the description, such as people, women, men, etc., "
        "with <img><|image_id|></img>. id represents the order in the list. "
        "The output should be concise and accurate, describing only the main content without various symbols. "
        "The reference template for outputting content is as follows: "
        "Two women walk in the park. The woman on the right is from <img><|image_1|></img>. The woman on the left is from <img><|image_2|></img>."
    )

    messages = [
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": [
                *placeholders,
                {"type": "text", "text": question},
            ]},
        ]

    # Preparation for inference
    text = processor.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    image_inputs, video_inputs = process_vision_info(messages)
    inputs = processor(
        text=[text],
        images=image_inputs,
        videos=video_inputs,
        padding=True,
        return_tensors="pt",
    )
    inputs = inputs.to("cuda")

    # Inference
    generated_ids = model.generate(**inputs, max_new_tokens=128)
    generated_ids_trimmed = [
        out_ids[len(in_ids) :] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
    ]
    output_text = processor.batch_decode(
        generated_ids_trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
    )

    print(output_text,"output_textoutput_textoutput_textoutput_textoutput_textoutput_text")
    print(output_text[0],"output_textoutput_textoutput_textoutput_textoutput_textoutput_text000000000000")

    # output_text = "123321"

    output_dict = {
        "task_type": "subject_driven",
        "instruction": output_text[0],
        "input_images": input_images,
        "output_image": orig_img_path
    }

    with open(opt.output_csv_path, "a", encoding="utf-8") as fw:
        fw.write(json.dumps(output_dict, ensure_ascii=False) + "\n")

import pandas as pd
def save_csv(num_bodies,file_dict,orig_img_path,orig10_img_path):
    
    csv_path = opt.output_csv_path
    body_paths = []
    face_paths = []
    for i in range(1, num_bodies + 1):
        # body_id = i，face_id = i + num_bodies
        body_path = file_dict.get(i, "")
        face_path = file_dict.get(i + num_bodies, "")
        body_paths.append(body_path)
        face_paths.append(face_path)

    row = {}
    row["face"] = face_paths
    row["body"] = body_paths
    row["orig_img"]   = orig_img_path
    row["orig10_img"] = orig10_img_path
    

    df = pd.DataFrame([row])
    os.makedirs(os.path.dirname(csv_path), exist_ok=True)
    if not os.path.exists(csv_path):
        df.to_csv(csv_path, index=False)
    else:
        df.to_csv(csv_path, mode='a', index=False, header=False)

class Worker:
    def __init__(self):


        # self.model_yolo = YOLO11_ONNX("/home/ubuntu/MyFiles/haoran/code/Data_process_talking/ultralytics/yolo11n.onnx")

        # self.grounding_model = load_model(
        #     model_config_path=GROUNDING_DINO_CONFIG, 
        #     model_checkpoint_path=GROUNDING_DINO_CHECKPOINT,
        #     device="cuda"
        # )
         
        # model_cfg = "configs/sam2.1/sam2.1_hiera_l.yaml"
        # sam2_checkpoint = "/home/ubuntu/MyFiles/haoran/code/Data_process_talking/samurai/sam2/checkpoints/sam2.1_hiera_large.pt"

        # self.video_predictor = build_sam2_video_predictor(model_cfg, sam2_checkpoint)
        # sam2_image_model = build_sam2(model_cfg, sam2_checkpoint)
        # self.image_predictor = SAM2ImagePredictor(sam2_image_model)

        # mmdet
        self.mmdet_model = init_detector(opt.det_config, opt.det_checkpoint, device="cuda")
        min_pixels = 16 * 28 * 28
        max_pixels = 20480 * 28 * 28
        self.model_id = "/home/ubuntu/MyFiles/vllm-qwen/Qwen2.5-VL-32B-Instruct"
        self.processor = AutoProcessor.from_pretrained(self.model_id,min_pixels=min_pixels, max_pixels=max_pixels)
        self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            self.model_id, torch_dtype=torch.bfloat16, device_map="auto",attn_implementation="flash_attention_2",
        )


    def __call__(self, item):
        if opt.is_local:
            vid_path = item['file_path']
        else:
            vid_path = item['file_path']

        try:
            result_first = extract_subtitle(vid_path, opt)
            for i in range(len(result_first)):
                result = result_first[i]
                print(result, "result_firstresult_firstresult_firstresult_first")
                if result[-1]:
                    sam2_vaild_frame(result, opt, self.mmdet_model, self.processor,self.model)

        except Exception as e:
            print(f"!!!!!!!!! Error process {vid_path}")
            print('Reason:', e)

        return item

def clean_csv(file_path):
    with open(file_path, 'r', encoding='utf-8-sig', errors='replace') as f:
        return [line.replace('\x00', '') for line in f]

parser = argparse.ArgumentParser(description='scene change detection and transitions detection')
parser.add_argument('--log_path', default='/home/ubuntu/MyFiles/haoran/code/Data_process_talking/pipeline_for_i2i_person/test/log/log.log', help="日志地址")
parser.add_argument('--output_csv_path', default='/home/ubuntu/MyFiles/haoran/code/Data_process_talking/pipeline_for_i2i_person/test/0611.csv')
parser.add_argument('--output_dir_root', default='/home/ubuntu/MyFiles/haoran/code/Data_process_talking/pipeline_for_i2i_person/test/0611/')
parser.add_argument('--input_csv_path', default='/home/ubuntu/MyFiles/haoran/code/Data_process_talking/pipeline_for_i2i_person/test/0603.csv')
parser.add_argument('--is_local', default=True, type=bool)
parser.add_argument("--ray_log_dir", type=str, default="/home/ubuntu/MyFiles/haoran/code/Data_process_talking/pipeline_for_i2i_person/test/log")

# parser.add_argument("--det-config",default="/home/ubuntu/MyFiles/haoran/code/Data_process_talking/mmpose-main/projects/rtmpose/yolox/humanart/yolox_x_8xb8-300e_humanart.py", help="Config file for detection")
# parser.add_argument("--det-checkpoint", default="/home/ubuntu/MyFiles/haoran/code/pose_code/cpk/yolox_x_8xb8-300e_humanart-a39d44ed.pth", help="Checkpoint file for detection")

# parser.add_argument("--det_checkpoint", default="/home/ubuntu/MyFiles/haoran/code/Data_process_talking/mmdetection-main/configs/rtmdet/rtmdet_l_swin_b_p6_4xb16-100e_coco-a1486b6f.pth", help="Checkpoint file for detection")
# parser.add_argument("--det_config",default="/home/ubuntu/MyFiles/haoran/code/Data_process_talking/mmdetection-main/configs/rtmdet/rtmdet_l_swin_b_p6_4xb16-100e_coco.py", help="Config file for detection")


parser.add_argument("--det_checkpoint", default="/home/ubuntu/MyFiles/haoran/code/Data_process_talking/mmdetection-main/configs/rtmdet/rtmdet_x_8xb32-300e_coco_20220715_230555-cc79b9ae.pth", help="Checkpoint file for detection")
parser.add_argument("--det_config",default="/home/ubuntu/MyFiles/haoran/code/Data_process_talking/mmdetection-main/configs/rtmdet/rtmdet_x_8xb32-300e_coco.py", help="Config file for detection")

opt = parser.parse_args()

if __name__ == '__main__':
    '''
    直接根据csv读取短视频即可
    '''
    os.makedirs(os.path.dirname(opt.log_path), exist_ok=True,mode=0o777)
    os.makedirs(os.path.dirname(opt.output_csv_path), exist_ok=True,mode=0o777)
    os.makedirs(opt.output_dir_root,exist_ok=True)
    logging.basicConfig(
            filename=opt.log_path,
            level=logging.INFO,
            format='%(asctime)s - %(levelname)s - %(message)s'
        )

    if opt.is_local:
        samples = list(csv.DictReader(open(opt.input_csv_path, "r", encoding="utf-8-sig")))
        print(samples,"samplessamplessamplessamples")
        worker = Worker()
        for item in samples:
            worker(item)

    else:
        ray.init(
            address="auto",
            runtime_env={
                "env_vars": {
                    "PYTHONPATH": ":".join([
                        "/home/ubuntu/Grounded-SAM-2",
                        "/home/ubuntu/MyFiles/haoran/code/Data_process_talking",
                    ]),
                    "HF_ENDPOINT": "https://hf-mirror.com",
                    "DEEPFACE_HOME": "/home/ubuntu/MyFiles/haoran/cpk/",
                }
            }
        )
        samples = ray.data.read_csv(opt.input_csv_path)
        predictions = samples.map(
            Worker,
            num_gpus=0.5,
            concurrency=40
        )
        predictions.write_csv("/home/ubuntu/MyFiles/haoran/code/Data_process_talking/pipeline_for_V2V_editor/data/batch-1/log_mask/")

        # samples = ray.data.read_csv(opt.input_csv_path)
        # predictions = samples.map_batches(
        #     Worker,
        #     num_gpus=1,
        #     batch_size=1,
        #     concurrency=1,
        # )
        # predictions.write_csv(opt.ray_log_dir)map_batches