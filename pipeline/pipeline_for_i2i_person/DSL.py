import os
import sys
sys.path.append("/home/ubuntu/MyFiles/haoran/code/Data_process_talking/DSL-FIQA-main")
import cv2
import torch
import numpy as np
import pandas as pd
import logging
from glob import glob
from tqdm import tqdm
from PIL import Image
from decord import VideoReader, cpu
from pyhocon import ConfigFactory
from models.iqa import IQA, degradation_Encoder, contrastive_loss

class Image(torch.utils.data.Dataset):
    def __init__(self, image_path, dataset, transform, num_crops=20, num_landmark=500, normalization=True, img_size=224):
        super(Image, self).__init__()

        self.img_name = image_path

        self.img = cv2.imread(image_path, cv2.IMREAD_COLOR)
        self.img = cv2.cvtColor(self.img, cv2.COLOR_BGR2RGB)
        self.img = np.array(self.img).astype('float32') / 255
        self.img = np.transpose(self.img, (2, 0, 1))
        self.landmark = np.load(image_path.replace('img', 'landmark').replace('.png', '.npy'))

        self.transform = transform
        self.num_landmark = num_landmark
        self.normalization = normalization

        c, h, w = self.img.shape
        new_h = img_size
        new_w = img_size

        self.img_patches = []

        self.not_landmark = []
        other_point = len(self.landmark) + 1
        self.points_patch = []

        for i in range(num_crops):
            self.filtered_landmark = []
            points = []
            top = np.random.randint(0, h - new_h)
            left = np.random.randint(0, w - new_w)
            patch = self.img[:, top: top + new_h, left: left + new_w]
            self.img_patches.append(patch)

            for idx in range(len(self.landmark)):
                if top <= self.landmark[idx, 1] <= top+new_h and left <= self.landmark[idx, 0] <= left+new_w:
                    self.filtered_landmark.append(idx)
                else:
                    self.not_landmark.append(self.landmark[idx,:])
            if len(self.filtered_landmark) < self.num_landmark:
                res = self.num_landmark - len(self.filtered_landmark)
                points = self.filtered_landmark
                points += [other_point] * res
            else:
                points_idx = np.random.choice(len(self.filtered_landmark), size=self.num_landmark, replace=False)
                points += [self.filtered_landmark[i] for i in points_idx]

            if self.normalization:
                points = np.array([x for x in points])
                array_min, array_max = points.min(), points.max()
                points = ((points - array_min) / (array_max - array_min + 1e-6)) * 2 - 1
                self.points_patch.append(points)

        self.points_patch = np.array(self.points_patch)
        self.img_patches = np.array(self.img_patches)

    def get_patch(self, idx):
        patch = self.img_patches[idx]
        landmark_patch = self.points_patch[idx]
        sample = {'d_img_org': patch, 'score': 0, 'd_name': self.img_name, 'landmark_org': landmark_patch}
        if self.transform:
            sample = self.transform(sample)
        return sample


def setup_seed(seed: int):
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


if __name__ == '__main__':
    cpu_num = 20
    os.environ['OMP_NUM_THREADS'] = str(cpu_num)
    os.environ['OPENBLAS_NUM_THREADS'] = str(cpu_num)
    os.environ['MKL_NUM_THREADS'] = str(cpu_num)
    os.environ['VECLIB_MAXIMUM_THREADS'] = str(cpu_num)
    os.environ['NUMEXPR_NUM_THREADS'] = str(cpu_num)
    torch.set_num_threads(cpu_num)

    setup_seed(20)
    criterion = torch.nn.MSELoss()

    # —— 1. 读取 config.conf，与原来完全一致 —— 
    with open("./config.conf") as f:
        conf_text = f.read()
    config = ConfigFactory.parse_string(conf_text)

    # —— 2. 加载模型权重，与原来完全一致 —— 
    ckpt_path_DE = os.path.join('./ckpt/custom/DE.pt')
    ckpt_path_net = os.path.join('./ckpt/custom/IQA.pt')

    # DE 模型
    DE = degradation_Encoder().cuda()
    DE.load_state_dict(torch.load(ckpt_path_DE), strict=False)

    # IQA 模型
    net = IQA(
        embed_dim=config["Train.embed_dim"],
        num_outputs=config["Train.num_outputs"],
        dim_mlp=config["Train.dim_mlp"],
        patch_size=config["Train.patch_size"],
        img_size=config["Train.img_size"],
        window_size=config["Train.window_size"],
        depths=config["Train.depths"],
        num_heads=config["Train.num_heads"],
        num_tab=config["Train.num_tab"],
        scale=config["Train.scale"],
        freq=config["Train.freq"],
        use_landmark=config["Train.use_landmark"],
        add_mlp=config["Train.add_mlp"]
    ).cuda()
    net.load_state_dict(torch.load(ckpt_path_net), strict=False)

    # 预定义 transform：和 Img 类里 get_patch 使用一致
    transform = transforms.Compose([
        Normalize(0.5, 0.5),
        ToTensor()
    ])

    # —— 3. 找到所有要处理的视频文件 —— 
    #    假设你的视频都放在 ./videos/ 目录下，后缀 .mp4
    video_dir = "./videos"
    video_paths = glob(os.path.join(video_dir, '*.mp4'))
    print(f"Found {len(video_paths)} videos under {video_dir}")

    # 最终我们会得到两个 list：all_pred、all_name
    all_pred = []
    all_name = []

    # 遍历每一个视频
    for vid_path in video_paths:
        vid_basename = os.path.basename(vid_path).rsplit('.', 1)[0]
        print(f"\n>>> 处理视频：{vid_path}")

        # 用 decord 按帧读取
        try:
            vr = VideoReader(vid_path, ctx=cpu(0))
            total_frame = len(vr)
            fps = vr.get_avg_fps()
            print(f"    视频总帧数={total_frame}, FPS={fps:.2f}")
        except Exception as e:
            print(f"    无法加载视频 {vid_path}: {e}")
            continue

        # 遍历这一视频的每一帧（如果帧数很多，建议按一定步长采样）
        # 例如：若视频帧非常多，可以选择每隔 `step` 帧取一张：
        step = 1  # 如果想每帧都处理，就写 1；如果想每隔 5 帧取一帧，就写 5
        selected_indices = list(range(0, total_frame, step))

        for frame_idx in tqdm(selected_indices, desc=f"Processing {vid_basename}"):
            try:
                # 1. 读取第 frame_idx 帧，得到一个 NumPy array，颜色顺序是 RGB
                frame_nd = vr[frame_idx].asnumpy()  # shape=(H, W, 3), dtype=uint8

                # 2. 把 NumPy 转为 PIL Image（后面的 Img.get_patch 需要 PIL）
                pil_img = Image.fromarray(frame_nd)

                # 3. 构造 Img 对象，注意这次传入 image=pil_img
                ImgObj = Img(
                    image=pil_img,
                    dataset=None,                  # 如果 Img 类里需要 dataset 标识，按需改
                    transform=transform,
                    num_crops=config["Train.num_crops"],
                    num_landmark=config["Train.num_landmark"],
                    normalization=config["Train.normalization"],
                    img_size=config["Train.img_size"]
                )

                # 4. 对每一帧做 num_crops 次裁切并推理，保持和原来一致
                avg_score = 0.0
                for c in range(config["Train.num_crops"]):
                    with torch.no_grad():
                        DE.eval()
                        net.eval()
                        patch_sample = ImgObj.get_patch(c)
                        patch = patch_sample['d_img_org'].cuda().unsqueeze(0)         # [1, C, H, W]
                        landmark = patch_sample['landmark_org'].cuda().unsqueeze(0)  # 按需调整 shape
                        style_q, __ = DE(patch)   # 你们原来是这么调用的
                        score = net(patch, style_q, landmark)
                        avg_score += score

                # 5. 求平均
                avg_score = (avg_score / config["Train.num_crops"]).cpu().item()

                # 6. 把结果 append 到列表
                all_pred.append(avg_score)
                # Name 可以用 “视频名_帧索引” 做唯一识别
                all_name.append(f"{vid_basename}_frame{frame_idx:06d}")

            except Exception as err:
                # 如果某一帧读取或推理出错，打印一条日志继续
                logging.warning(f"  帧 {frame_idx} 处理失败：{err}")
                continue

    # —— 4. 把所有预测结果存到 CSV —— 
    df = pd.DataFrame({'Name': all_name, 'Predict': all_pred})
    save_dir = "./result/custom"
    os.makedirs(save_dir, exist_ok=True)
    df.to_csv(os.path.join(save_dir, 'prediction_from_videos.csv'), index=False)
