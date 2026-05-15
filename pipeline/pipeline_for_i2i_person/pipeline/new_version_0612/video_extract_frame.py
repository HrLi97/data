### 这是从视频中去获得有效的训练数据对，包括图片完整的描述，和persons>2的mask图片，和原图

### 首先检查视频的分辨率，分段(5s)提取一张图片，为了防止复制粘贴，从最后的1s提取ref imgs 然后要校验人脸是否一致

import ffmpeg
import json
import os
import subprocess
import argparse
import csv
from decord import VideoReader, cpu, gpu
# import ray
import sys
import supervision as sv
sys.path.append("/mnt/cfs/shanhai/lihaoran/project/code/Data_process_talking/pipeline")
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
sys.path.append("/mnt/cfs/shanhai/lihaoran/project/code/Data_process_talking")
from utils.detect_body import *
from utils.find_person_mmdet_one_and_two import *
from utils.face_similarity import *
import pycocotools.mask as mask_util
import logging
from utils.detect_subtitles import detect_subtitles
sys.path.insert(0,"/mnt/cfs/shanhai/lihaoran/project/code/Data_process_talking/pipeline/CLIB-FIQA-main")
from retinaface import RetinaFace
from mmdet.apis import init_detector, inference_detector
from inference import FaceQualityModel
from collections import defaultdict
MIN_VIDEO_FRAME = 81
FACE_MATCH_THRESH = 0.6
FACE_QUALITY_THRESH = 0.35
import easyocr
reader = easyocr.Reader(['ch_sim','en'],gpu=True)


def read_video_with_decord(video_path, use_gpu=True):
    device = gpu(0) if use_gpu else cpu(0)
    vr = VideoReader(video_path, ctx=cpu(0))
    frame = vr[0]
    if hasattr(frame, "asnumpy"):
        frame = frame.asnumpy()
    elif hasattr(frame, "numpy"):
        frame = frame.numpy()
    height, width = frame.shape[:2]
    total_frame = len(vr)
    return vr,total_frame,height,width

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

    cv2.imwrite("/mnt/cfs/shanhai/lihaoran/project/code/Data_process_talking/pipeline/pipeline_for_i2i_person/test/face/body_ok.jpg", bgr[y1:y2, x1:x2])
    cv2.imwrite("/mnt/cfs/shanhai/lihaoran/project/code/Data_process_talking/pipeline/pipeline_for_i2i_person/test/face/face_ok.jpg", roi_single[fy1_rel:fy2_rel, fx1_rel:fx2_rel])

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

    output_dir = "/mnt/cfs/shanhai/lihaoran/project/code/Data_process_talking/pipeline/pipeline_for_i2i_person/test/face"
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

def extract_subtitle_whole(video_path, opt):
    """
    对整个视频一次性检测黑边+字幕，并裁剪出最佳的子视频。
    """
    results = []
    min_height_after_crop = 1080  # 裁剪后最小高度
    crop_flag = False

    # 1. 读取视频并检查分辨率
    try:
        print(video_path,"video_pathvideo_pathvideo_pathvideo_pathvideo_pathvideo_path")
        vr, total_frame, height, width = read_video_with_decord(video_path, use_gpu=False)
        logging.info(f"Processing video: {video_path}, width={width}, height={height}")
        if width < 1920 or height < 1080:
            # 分辨率太小，跳过
            return results
        fps = vr.get_avg_fps()
        duration = total_frame / fps
    except Exception as e:
        logging.error(f"Error loading video {video_path}: {e}")
        return results

    # 2. 批量读取所有帧   这里设置了10帧的跳帧读取
    frame_indices = list(range(0,total_frame,50))
    # print(frame_indices,"frame_indicesframe_indices")
    batch = vr.get_batch(frame_indices).asnumpy()

    # 3. 遍历帧，收集黑边和字幕位置
    top_borders, bottom_borders = [], []
    overall_min_sub_y = float('inf')
    y_offset = int(height * 0.60)

    for frame in batch:
        # 黑边检测
        top, bottom = detect_top_black_border(frame)
        top_borders.append(top)
        bottom_borders.append(bottom)

        # 字幕检测
        sub_roi = frame[y_offset:height, :]
        subtitle_boxes_rel, _ = detect_subtitles(sub_roi, sub_roi.shape[0], 1)
        if subtitle_boxes_rel:
            for sbox in subtitle_boxes_rel:
                # sbox 中每个点的 y 坐标需要加上 y_offset
                ys = [y + y_offset for _, y in sbox]
                overall_min_sub_y = min(overall_min_sub_y, min(ys))

    # 4. 计算最终裁剪上下边界
    final_top = max(top_borders) if top_borders else 0
    final_bottom = min(bottom_borders) if bottom_borders else height
    if overall_min_sub_y != float('inf'):
        final_bottom = min(final_bottom, overall_min_sub_y + 1)

    # 判断是否需要裁剪
    need_crop_top = final_top > 10
    need_crop_bottom = final_bottom < height - 10 or overall_min_sub_y != float('inf')

    crop_y = final_top if need_crop_top else 0
    lower = final_bottom + 1
    crop_h = max(1, lower - crop_y)

    removed = crop_y + (height - lower)
    if removed < height * 0.1:
        # 认为裁剪收益太小，不做裁剪
        results.append((0, 0, total_frame - 1, 0, height, video_path, True))
        return results

    # 5. 执行裁剪（或标记不可用）
    dirname, filename = os.path.split(video_path)
    name, ext = os.path.splitext(filename)
    seg_crop_path = os.path.join(dirname, f"{name}_crop{ext}")

    if os.path.exists(seg_crop_path):
        results.append((0, 0, total_frame - 1, crop_y, crop_h, None, crop_flag))
        return results

    if crop_h >= min_height_after_crop:
        cmd = [
            "ffmpeg",
            "-i", video_path,
            "-vf", f"crop={width}:{crop_h}:0:{crop_y}",
            "-ss", f"0",
            "-t", f"{duration:.3f}",
            "-y",
            seg_crop_path
        ]
        subprocess.run(cmd, check=True)
        crop_flag = True
        results.append((0, 0, total_frame - 1, crop_y, crop_h, seg_crop_path, crop_flag))
    else:
        results.append((0, 0, total_frame - 1, crop_y, crop_h, None, crop_flag))

    return results


# def sam2_vaild_frame(result, opt, model_yolo,grounding_model, image_predictor, video_predictor)
def sam2_vaild_frame(video_path, opt,grounding_model, image_predictor, mmdet_model, face_quality, adaface_similarity):

    # video_path = result[-2]
    name = video_path.split("/")[-1].split(".")[0]
    root_path = opt.output_dir_root
    os.makedirs(root_path,exist_ok=True)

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
    
    # 首先对10%的视频帧进行人体的判断，并截图，截完的图必须是一个人不能两个人；然后对后90%的帧进行人体对应的判断，多人，判断是否符合，符合就加到valid列表
    split_idx = total_frame // 10
    first_10_frames_index = list(range(split_idx))
    last_90_frames_index = list(range(split_idx, total_frame))

    # first_10_frames = vr.get_batch(first_10_frames_index).asnumpy()
    # last_90_frames = vr.get_batch(last_90_frames_index).asnumpy()

    best_score = 0

    # 在函数开头，初始化一个空列表来保存“最佳人脸”条目
    best_faces = []  # 每项是 dict: {'crop': np.ndarray, 'score': float, 'output_msg': str}
    # 2. 在前 10% 找到仅有 <=1 个人的那一帧，截取为参考图;保存为零时图片，但是同一个人只需要一张
    # for frame_idx, frame in enumerate(first_10_frames):
    for frame_idx in range(split_idx):
        frame = vr[frame_idx].asnumpy()  
        # mmdet的人体检测 判断人脸，保存下来，用于之后的判断
        result = []
        flag = False
        person_boxes = detect_person_mmdet(frame, inference_detector, mmdet_model, score_thr=0.7)

        if not (1 <= len(person_boxes) <= 2):
            continue

        print(len(person_boxes),"person_boxesperson_boxesperson_boxes")
        for idx, (x1, y1, x2, y2) in enumerate(person_boxes):
            crop = frame[y1:y2, x1:x2]
            crop = cv2.cvtColor(crop, cv2.COLOR_RGB2BGR)
            # body_path = os.path.join(root_path,"body")
            # os.makedirs(body_path,exist_ok=True)
            # ref_path = os.path.join(body_path,f"{name}_{frame_idx}_{idx}_body.jpg")
            # cv2.imwrite(ref_path, crop)

            # 检测人脸：retinaface 返回 dict of faceboxes
            # faces = face_detector(crop)
            faces = RetinaFace.detect_faces(crop)
            print(faces,"facesfacesfacesfacesfaces")
            valid_faces = {face_id: data
                for face_id, data in faces.items() if data.get("score", 0) >= 0.8
            }
            # 这里检测一个人的人体框内是否存在第二个人脸 存在就舍弃
            if len(valid_faces) != 1:
                continue

            face_key, face_data = next(iter(valid_faces.items()))
            x1f, y1f, x2f, y2f = face_data["facial_area"]  # 人脸框，相对于 crop 坐标
            face_img = crop[y1f:y2f, x1f:x2f]
            # face_path = os.path.join(root_path,"face")
            # os.makedirs(face_path,exist_ok=True)
            # face_path = os.path.join(face_path,f"{name}_{idx}_{face_key}_face.jpg")
            # cv2.imwrite(face_path, face_img)

            # 3) 质量打分
            quality_preds,output_msg = face_quality.predict_score(face_img)
            print(quality_preds,"quality_predsquality_predsquality_predsquality_preds")
            print(output_msg,"output_msgoutput_msgoutput_msgoutput_msg")
            if quality_preds <= FACE_QUALITY_THRESH:
                break

            # # —— 核心：去重 & 更新 best_faces —— 
            matched = False
            for entry in best_faces:
                print(face_img.shape,"face_imgface_imgface_imgface_img")
                print(entry['face'].shape,"entry['face']entry['face']entry['face']")
                sim = adaface_similarity.predict_similarity(entry['face'], face_img)
                iou = compute_iou(entry['bbox'], (x1, y1, x2, y2))
                print(iou,"iouuuuuuuuuuuuuuuu")
                print(sim,"simsimsimsimsimsimsimsimsim")
                # if sim >= face_match_thresh:
                if sim >= FACE_MATCH_THRESH:
                    matched = True
                    # 同一个人的新分数更高，则更新
                    if quality_preds > entry['score']:
                        entry.update({
                            'face': face_img.copy(),
                            'body': crop.copy(),
                            'bbox': (x1, y1, x2, y2),
                            'score': quality_preds,
                            'output_msg': output_msg,
                            'frame_idx': frame_idx,
                            'box_idx': idx
                        })
                    break

                # 这里还需要计算iou 大于0.5就退出，不去append
                if sim < FACE_MATCH_THRESH and iou > 0.5 :
                    matched = True
                    break
                    
            # 如果没匹配到任何已存人脸，就插入新条目
            if not matched:
                # 保存进去和进行相似度对比之前都需要经过resize到
                best_faces.append({
                    'face': face_img.copy(),
                    'body': crop.copy(),
                    'bbox': (x1, y1, x2, y2),
                    'score': quality_preds,
                    'output_msg': output_msg,
                    'frame_idx': frame_idx,
                    'box_idx': idx
                })

    # print(best_faces,"best_facesbest_facesbest_facesbest_faces")
    # save_and_visual(best_faces,root_path)
    n_refs = len(best_faces)
    if not (2 <= n_refs <= 3):
        return

    # 这里已经将ref找好了，需要从后面的90帧去找gt，满足大于2个ref在内 得分超过某种阈值
    valid_frames = []
    frame_scores = []
    # for frame_idx1, frame in enumerate(last_90_frames):
    for frame_idx in range(split_idx,total_frame):
        print(frame_idx,"frame_idxframe_idxframe_idx")
        # frame_idx = split_idx + frame_idx1
        frame = vr.get_frame(frame_idx).asnumpy()  
        # all_ok标志位表示这一帧是否合格
        all_ok = True
        # 评分判断
        person_quality = []
        person_sim     = []
        person_boxes = detect_person_mmdet(frame, inference_detector, mmdet_model, score_thr=0.7)
        # 找到2-3人的场景
        if not (2 <= len(person_boxes) <= 3):
            continue

        # 然后抠出来人脸，去和best_faces中的人脸进行相似度对比，都需要大于一定的阈值 0.8
        for idx, (x1, y1, x2, y2) in enumerate(person_boxes):
            single_person = frame[y1:y2, x1:x2]
            single_person_bgr = cv2.cvtColor(single_person, cv2.COLOR_RGB2BGR)
            # 我需要去检测他的准确情况，侧脸和后脑勺的conf
            single_face = RetinaFace.detect_faces(single_person_bgr)
            valid_faces = {face_id: data
                for face_id, data in single_face.items() if data.get("score", 0) >= 0.9
            }
            if len(valid_faces) < 1:
                all_ok = False
                break

            face_key, face_data = next(iter(valid_faces.items()))
            x1f, y1f, x2f, y2f = face_data["facial_area"]
            single_face_img = single_person_bgr[y1f:y2f, x1f:x2f]
            quality_preds,output_msg = face_quality.predict_score(single_face_img)
            if quality_preds <= FACE_QUALITY_THRESH:
                all_ok = False
                break
            person_quality.append(quality_preds)

            # 将每一个single_face_img去与best_faces中的face进行相似度对比
            # 相似度匹配：只要在 best_faces 中找到一个相似度 ≥ 阈值的，就算该人 OK 但是不能太高 太高的话相似度就太大了
            sims = [adaface_similarity.predict_similarity(entry['face'], single_face_img) for entry in best_faces]
            print(sims,"simssimssimssims")
            max_sim = max(sims) if sims else 0.0
            print(max_sim,"max_simmax_simmax_simmax_sim")
            if not (0.6 <= max_sim <= 0.85):
                all_ok = False
                break
            person_sim.append(max_sim)

        if not all_ok:
            print(frame_idx,"frame_idxframe_idxframe_idx不合格")
            continue

        # 表示这一帧是合格的
        avg_q = float(np.mean(person_quality))
        avg_sim = float(np.mean(person_sim))
        combined = (avg_q + avg_sim) / 2.0

        #这里保存得分+frame号 之后直接从帧号去保存图片
        frame_scores.append({
            'frame_idx': frame_idx,
            'combined_score': combined
        })

    print(frame_scores,"frame_scoresframe_scoresframe_scores")
    print(len(frame_scores),"l;eneeeeeeeeeeeeeeframe_scoresframe_scoresframe_scores")

    # 3) 按 frame_idx//50 分组，下采样：每组只留 combined_score 最高的一帧
    groups = defaultdict(list)
    for entry in frame_scores:
        bin_id = entry['frame_idx'] // 50
        groups[bin_id].append(entry)

    selected = []
    for bin_id, entries in groups.items():
        best = max(entries, key=lambda x: x['combined_score'])
        selected.append(best)

    # 按帧号排序，并取出索引
    selected.sort(key=lambda x: x['frame_idx'])
    selected_frame_indices = [e['frame_idx'] for e in selected]

    print("最终选出的帧索引：", selected_frame_indices)

    # 如果存在帧索引，直接取出来，还要完成ref和gt之间的配对
    # best_faces中存在ref selected_frame_indices代表gt的索引
    n_refs = len(best_faces)
    if selected_frame_indices and 2 <= n_refs <= 3:
        # out_dir = f"/mnt/cfs/shanhai/lihaoran/project/code/Data_process_talking/pipeline/pipeline_for_i2i_person/test/0613_out/{name}"
        # jsonl_path = "/mnt/cfs/shanhai/lihaoran/project/code/Data_process_talking/pipeline/pipeline_for_i2i_person/test/0613_out/out.jsonl"
        out_dir = f"{root_path}/{name}"
        save_pairs_and_dump_jsonl(best_faces,selected_frame_indices,vr,out_dir,opt.jsonl_path)

import os
import json
import cv2

def compute_iou(boxA, boxB):
    """
    boxA, boxB: (x1,y1,x2,y2)
    return: IoU float
    """
    xA = max(boxA[0], boxB[0])
    yA = max(boxA[1], boxB[1])
    xB = min(boxA[2], boxB[2])
    yB = min(boxA[3], boxB[3])
    inter_w = max(0, xB - xA)
    inter_h = max(0, yB - yA)
    inter = inter_w * inter_h
    areaA = (boxA[2]-boxA[0])*(boxA[3]-boxA[1])
    areaB = (boxB[2]-boxB[0])*(boxB[3]-boxB[1])
    union = areaA + areaB - inter
    return inter/union if union>0 else 0.0

def save_pairs_and_dump_jsonl(best_faces,selected_frame_indices,vr,out_dir,jsonl_path):

    os.makedirs(out_dir, exist_ok=True)

    # 1. 保存所有 best_faces
    ref_paths = []
    for i, entry in enumerate(best_faces):
        path = os.path.join(out_dir, f"ref_{i}.jpg")
        cv2.imwrite(path, entry['body'])
        ref_paths.append(path)

    # 2. 保存所有 selected frames
    gt_paths = []
    for idx in selected_frame_indices:
        frame = vr.get_batch([idx]).asnumpy()[0]      # RGB ndarray
        bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
        path = os.path.join(out_dir, f"gt_{idx}.jpg")
        cv2.imwrite(path, bgr)
        gt_paths.append(path)

    # 3. 保存 gts，并为每一个输出一条 jsonl
    with open(jsonl_path, "a") as fw:
        for idx in selected_frame_indices:
            # 3.1 读取并保存这一帧
            frame = vr.get_batch([idx]).asnumpy()[0]
            bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
            gt_fn = f"gt_{idx}.jpg"
            gt_path = os.path.join(out_dir, gt_fn)
            cv2.imwrite(gt_path, bgr)

            instruction = ""

            # 3.3 写入一行
            record = {
                "task_type": "subject-driven",
                "instruction": instruction,
                "input_images": ref_paths,
                "output_image": gt_path
            }
            fw.write(json.dumps(record, ensure_ascii=False) + "\n")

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
        self.face_quality = FaceQualityModel("/mnt/cfs/shanhai/lihaoran/project/code/pipeline/pipeline/pipeline_for_i2i_person/util/RN50.pt","/mnt/cfs/shanhai/lihaoran/project/code/pipeline/pipeline/pipeline_for_i2i_person/util/CLIB-FIQA_R50.pth")

        self.grounding_model = None
        self.image_predictor = None
        
        self.adaface_similarity = AdaFaceMatcher()
        self.mmdet_model = init_detector(opt.det_config, opt.det_checkpoint, device="cuda")


    def __call__(self, item):
        '''
        从视频前10%获取单人物截图(3人以下), 然后从后方获取配对图像对(实行方案)
        '''
        if opt.is_local:
            vid_path = item['file_path']
        else:
            vid_path = item['file_path']

        # try:
        # 不做字幕检测了 根据数据情况修改
        # result_first = extract_subtitle_whole(vid_path, opt)
        # # results.append((0, 0, total_frame - 1, crop_y, crop_h, seg_crop_path, crop_flag))
        # for i in range(len(result_first)):
        #     result = result_first[i]
        #     print(result, "result_firstresult_firstresult_firstresult_first")
        #     if result[-1]:
        #         sam2_vaild_frame(result, opt,self.grounding_model, self.image_predictor, self.mmdet_model, self.face_quality, self.adaface_similarity)

        sam2_vaild_frame(vid_path, opt,self.grounding_model, self.image_predictor, self.mmdet_model, self.face_quality, self.adaface_similarity)


        # except Exception as e:
        #     print(f"!!!!!!!!! Error process {vid_path}")
        #     print('Reason:', e)

        return item

def clean_csv(file_path):
    with open(file_path, 'r', encoding='utf-8-sig', errors='replace') as f:
        return [line.replace('\x00', '') for line in f]

parser = argparse.ArgumentParser(description='scene change detection and transitions detection')
parser.add_argument('--log_path', default='/mnt/cfs/shanhai/lihaoran/project/code/Data_process_talking/pipeline/pipeline_for_i2i_person/test/log/log.log', help="日志地址")
parser.add_argument('--jsonl_path', default='/mnt/cfs/shanhai/lihaoran/project/code/Data_process_talking/pipeline/pipeline_for_i2i_person/data/r2v_batch1_out.jsonl')
parser.add_argument('--output_dir_root', default='/mnt/cfs/shanhai/lihaoran/project/code/Data_process_talking/pipeline/pipeline_for_i2i_person/data/r2v_batch1/')
parser.add_argument('--input_csv_path', default='/mnt/cfs/shanhai/lihaoran/project/code/Data_process_talking/pipeline/pipeline_for_i2i_person/data/r2v_batch1_cut.csv')
parser.add_argument('--is_local', default=True, type=bool)
parser.add_argument("--ray_log_dir", type=str, default="/mnt/cfs/shanhai/lihaoran/project/code/Data_process_talking/pipeline/pipeline_for_i2i_person/test/log")

# parser.add_argument("--det-config",default="/mnt/cfs/shanhai/lihaoran/project/code/Data_process_talking/mmpose-main/projects/rtmpose/yolox/humanart/yolox_x_8xb8-300e_humanart.py", help="Config file for detection")
# parser.add_argument("--det-checkpoint", default="/home/ubuntu/MyFiles/haoran/code/pose_code/cpk/yolox_x_8xb8-300e_humanart-a39d44ed.pth", help="Checkpoint file for detection")

# parser.add_argument("--det_checkpoint", default="/mnt/cfs/shanhai/lihaoran/project/code/Data_process_talking/mmdetection-main/configs/rtmdet/rtmdet_l_swin_b_p6_4xb16-100e_coco-a1486b6f.pth", help="Checkpoint file for detection")
# parser.add_argument("--det_config",default="/mnt/cfs/shanhai/lihaoran/project/code/Data_process_talking/mmdetection-main/configs/rtmdet/rtmdet_l_swin_b_p6_4xb16-100e_coco.py", help="Config file for detection")

parser.add_argument("--det_checkpoint", default="/mnt/cfs/shanhai/lihaoran/project/code/Data_process_talking/mmdetection-main/configs/rtmdet/rtmdet_x_8xb32-300e_coco_20220715_230555-cc79b9ae.pth", help="Checkpoint file for detection")
parser.add_argument("--det_config",default="/mnt/cfs/shanhai/lihaoran/project/code/Data_process_talking/mmdetection-main/configs/rtmdet/rtmdet_x_8xb32-300e_coco.py", help="Config file for detection")

opt = parser.parse_args()

