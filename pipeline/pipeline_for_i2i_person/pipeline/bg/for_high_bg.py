# 用来从json中读取图像，找到合格的图片，将target的bg给分离出来，重写json 

import argparse
import csv
import json
import os
import ray
# 用到yolo把人抠出来 用inpainting修复 写入json 
import cv2
import sys
sys.path.append("/mnt/cfs/shanhai/lihaoran/project/code/Data_process_talking/pipeline/PixelHacker")
from InpaintingModule import PixelHacker

min_resolution = 1024

def is_resolution_ok(img, min_size=1000):
    h, w = img.shape[:2]
    return h > min_size and w > min_size

def process_images(PixelHacker, yolo, faceDet, ):
    # Load the JSON file
    with open(opt.input_json_path, 'r', encoding='utf-8') as f:
        records = json.load(f)

    updated_records = []
    for rec in records:
        img_path = rec.get('image_path') or rec.get('path')
        if not img_path or not os.path.isfile(img_path):
            # skip if file missing
            continue

        img = cv2.imread(img_path)
        if img is None:
            # skip unreadable images
            continue

        if not is_resolution_ok(img, min_resolution):
            continue

        # 2. 图像质量评估
        quality = pixel_hacker.estimate_quality(img)
        if quality < min_quality:
            continue

        # 3. 背景分离
        #    假设 PixelHacker.extract_bg 返回背景图（BGR numpy array）
        bg = pixel_hacker.extract_bg(img)

        # 4. 保存背景图
        base, _ = os.path.splitext(img_path)
        bg_path = f"{base}_bg.png"
        cv2.imwrite(bg_path, bg)

        # 5. 更新记录
        rec['bg_path'] = bg_path
        rec['quality'] = float(quality)
        updated_records.append(rec)

    # Write updated JSON
    with open(output_json_path, 'w', encoding='utf-8') as f:
        json.dump(updated_records, f, ensure_ascii=False, indent=4)
    print(f"Processed {len(updated_records)} images; output written to {output_json_path}")
    

class Worker:
    def __init__(self):
        self.pixelHacker = PixelHacker("/mnt/cfs/shanhai/lihaoran/project/code/Data_process_talking/pipeline/PixelHacker/config/PixelHacker_sdvae_f8d4.yaml","/mnt/cfs/shanhai/lihaoran/project/code/Data_process_talking/pipeline/ckps/PixelHacker")
        self.yolo = Yolo()
        
        
    def __call__(self, item):
        if opt.is_local:
            vid_path = item['file_path']
        else:
            vid_path = item['file_path']

        # try:
        # result_first = extract_subtitle_whole(vid_path, opt)
        # 不做字幕检测了 根据数据情况修改
        # # results.append((0, 0, total_frame - 1, crop_y, crop_h, seg_crop_path, crop_flag))
        # for i in range(len(result_first)):
        #     result = result_first[i]
        #     print(result, "result_firstresult_firstresult_firstresult_first")
        #     if result[-1]:
        #         sam2_vaild_frame(result, opt,self.grounding_model, self.image_predictor, self.mmdet_model, self.face_quality, self.adaface_similarity)

        # except Exception as e:
        #     print(f"!!!!!!!!! Error process {vid_path}")
        #     print('Reason:', e)

        return item

parser = argparse.ArgumentParser(description='scene change detection and transitions detection')
parser.add_argument('--input_json_path', default='/mnt/cfs/shanhai/lihaoran/project/code/Data_process_talking/pipeline/pipeline_for_i2i_person/data/r2v_batch1_out.jsonl')
parser.add_argument('--output_dir_root', default='/mnt/cfs/shanhai/lihaoran/project/code/Data_process_talking/pipeline/pipeline_for_i2i_person/data/r2v_batch1/')

parser.add_argument('--is_local', default=True, type=bool)
parser.add_argument("--ray_log_dir", type=str, default="/mnt/cfs/shanhai/lihaoran/project/code/Data_process_talking/pipeline/pipeline_for_i2i_person/test/log")
parser.add_argument("--det_checkpoint", default="/mnt/cfs/shanhai/lihaoran/project/code/Data_process_talking/mmdetection-main/configs/rtmdet/rtmdet_x_8xb32-300e_coco_20220715_230555-cc79b9ae.pth", help="Checkpoint file for detection")
parser.add_argument("--det_config",default="/mnt/cfs/shanhai/lihaoran/project/code/Data_process_talking/mmdetection-main/configs/rtmdet/rtmdet_x_8xb32-300e_coco.py", help="Config file for detection")
opt = parser.parse_args()


if __name__ == '__main__':
    os.makedirs(os.path.dirname(opt.input_json_path), exist_ok=True,mode=0o777)
    os.makedirs(opt.output_dir_root,exist_ok=True)

    if opt.is_local:
        
        samples = []
        with open(opt.input_json,"r") as json_file:
            for line in json_file:
                line = line.strip()
                if not line:
                    continue
                samples.append(json.loads(line))

        worker = Worker()
        for item in samples:
            worker(item)

    else:
        ray.init(
            address="auto",
            runtime_env={
                "env_vars": {
                    "PYTHONPATH": ":".join([
                        
                    ]),
                    "HF_ENDPOINT": "https://hf-mirror.com",
                    "DEEPFACE_HOME": "/home/ubuntu/MyFiles/haoran/cpk/",
                }
            }
        )
        samples = ray.data.read_csv(opt.input_csv_path)
        predictions = samples.map(
            Worker,
            num_gpus=1,
            # num_cpus=2,
            concurrency=20,
        )
        predictions.write_csv("/mnt/cfs/shanhai/lihaoran/project/code/Data_process_talking/pipeline_for_V2V_editor/data/batch-1/log_mask/")

        # samples = ray.data.read_csv(opt.input_csv_path)
        # predictions = samples.map_batches(
        #     Worker,
        #     num_gpus=1,
        #     batch_size=1,
        #     concurrency=1,
        # )
        # predictions.write_csv(opt.ray_log_dir)map_batches