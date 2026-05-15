# rf_repo_detector.py
from typing import List, Dict, Tuple, Optional
import numpy as np
import cv2
import torch
import torch.backends.cudnn as cudnn

import sys
sys.path.append("/mnt/cfs/shanhai/lihaoran/Data_process/pipeline_for_openhuman/utils/Pytorch_Retinaface")

from data import cfg_mnet, cfg_re50
from layers.functions.prior_box import PriorBox
from utils.nms.py_cpu_nms import py_cpu_nms
from models.retinaface import RetinaFace as RFModel
from utils.box_utils import decode, decode_landm

RETINA_WEIGHTS = "/mnt/cfs/shanhai/lihaoran/Data_process/pipeline_for_openhuman/utils/Pytorch_Retinaface/Resnet50_Final.pth"
RETINA_NETWORK = "resnet50"  
RETINA_USE_CPU = False
RETINA_CONF = 0.02
RETINA_NMS = 0.4
RETINA_ORIGIN_SIZE = True
RETINA_TARGET_SIZE = 1600
RETINA_MAX_SIZE = 2150


class _RetinaBackboneDetector:
    def __init__(self):
        self.conf_th = float(RETINA_CONF)
        self.nms_th = float(RETINA_NMS)
        self.origin_size = bool(RETINA_ORIGIN_SIZE)
        self.target_size = int(RETINA_TARGET_SIZE)
        self.max_size = int(RETINA_MAX_SIZE)

        self.device = torch.device("cpu" if RETINA_USE_CPU else ("cuda" if torch.cuda.is_available() else "cpu"))
        if self.device.type == "cuda":
            cudnn.benchmark = True

        if RETINA_NETWORK == "mobile0.25":
            self.cfg = cfg_mnet
        elif RETINA_NETWORK == "resnet50":
            self.cfg = cfg_re50
        else:
            raise ValueError("RETINA_NETWORK must be 'mobile0.25' or 'resnet50'")

        self.net = RFModel(cfg=self.cfg, phase='test')
        self._load_model(RETINA_WEIGHTS, RETINA_USE_CPU)
        self.net.eval().to(self.device)
        torch.set_grad_enabled(False)

    def _load_model(self, pretrained_path: str, load_to_cpu: bool):
        print(f"[RetinaFace] load weights: {pretrained_path}")
        if load_to_cpu:
            state = torch.load(pretrained_path, map_location="cpu")
        else:
            dev = torch.cuda.current_device() if torch.cuda.is_available() else "cpu"
            state = torch.load(pretrained_path, map_location=(lambda s, l: s.cuda(dev)) if dev != "cpu" else "cpu")
        if isinstance(state, dict) and "state_dict" in state:
            state = state["state_dict"]
        if isinstance(state, dict):
            new_state = {}
            for k, v in state.items():
                if k.startswith("module."):
                    k = k[len("module."):]
                new_state[k] = v
            state = new_state
        self.net.load_state_dict(state, strict=False)

    def _preprocess(self, bgr: np.ndarray):
        img = np.float32(bgr)
        im_shape = img.shape
        im_size_min = np.min(im_shape[0:2])
        im_size_max = np.max(im_shape[0:2])
        resize = float(self.target_size) / float(im_size_min)
        if np.round(resize * im_size_max) > self.max_size:
            resize = float(self.max_size) / float(im_size_max)
        if self.origin_size:
            resize = 1.0
        if resize != 1.0:
            img = cv2.resize(img, None, fx=resize, fy=resize, interpolation=cv2.INTER_LINEAR)

        im_h, im_w, _ = img.shape
        scale = torch.tensor([img.shape[1], img.shape[0], img.shape[1], img.shape[0]], dtype=torch.float32)

        img -= (104, 117, 123)
        img = img.transpose(2, 0, 1)
        img_t = torch.from_numpy(img).unsqueeze(0).to(self.device)
        scale = scale.to(self.device)
        return img_t, scale, float(resize), (im_h, im_w)

    def detect(self, bgr: np.ndarray) -> np.ndarray:
        if bgr is None or bgr.size == 0:
            return np.empty((0, 4), dtype=np.float32)

        img_t, scale, resize, (im_h, im_w) = self._preprocess(bgr)
        loc, conf, landms = self.net(img_t)

        priorbox = PriorBox(self.cfg, image_size=(im_h, im_w))
        priors = priorbox.forward().to(self.device)
        prior_data = priors.data

        boxes = decode(loc.data.squeeze(0), prior_data, self.cfg['variance'])
        boxes = boxes * scale / resize
        boxes = boxes.cpu().numpy()

        scores = conf.squeeze(0).data.cpu().numpy()[:, 1]
        keep = np.where(scores > self.conf_th)[0]
        if keep.size == 0:
            return np.empty((0, 4), dtype=np.float32)
        boxes = boxes[keep]
        scores = scores[keep]

        order = scores.argsort()[::-1]
        boxes = boxes[order]
        scores = scores[order]
        dets = np.hstack((boxes, scores[:, None])).astype(np.float32, copy=False)
        keep_idx = py_cpu_nms(dets, self.nms_th)
        dets = dets[keep_idx, :]

        if dets.size == 0:
            return np.empty((0, 4), dtype=np.float32)
        return dets[:, :4]


# 进程内单例
_DETECTOR_SINGLETON: Optional[_RetinaBackboneDetector] = None

def get_detector() -> _RetinaBackboneDetector:
    global _DETECTOR_SINGLETON
    if _DETECTOR_SINGLETON is None:
        _DETECTOR_SINGLETON = _RetinaBackboneDetector()
    return _DETECTOR_SINGLETON


class FaceAreaJudgeRetinaFull:
    def __init__(self, frames_to_sample: int = 24, frame_stride: int = 0):
        self.frames_to_sample = frames_to_sample
        self.frame_stride = frame_stride
        self.detector = get_detector()

    def _sample_frames(self, cap: cv2.VideoCapture, total: int) -> List[np.ndarray]:
        frames = []
        if total <= 0:
            return frames
        stride = self.frame_stride if self.frame_stride > 0 else max(1, total // max(1, self.frames_to_sample))
        idxs = list(range(0, total, stride))[:self.frames_to_sample]
        for idx in idxs:
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ok, bgr = cap.read()
            if ok and bgr is not None:
                frames.append(bgr)
        return frames

    def face_area_ratio_on_frame(self, bgr: np.ndarray) -> float:
        h, w = bgr.shape[:2]
        if h == 0 or w == 0:
            return 0.0
        boxes = self.detector.detect(bgr)
        if boxes.size == 0:
            return 0.0
        frame_area = float(h * w)
        ratios = []
        for (x1, y1, x2, y2) in boxes:
            fw = max(0.0, float(x2) - float(x1))
            fh = max(0.0, float(y2) - float(y1))
            if fw == 0.0 or fh == 0.0:
                continue
            ratios.append((fw * fh) / frame_area)
        return max(ratios) if ratios else 0.0

    def summarize_video(self, video_path: str) -> Dict[str, float]:
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            return {"face_ratio_max": 0.0, "face_ratio_mean": 0.0, "frames_used": 0}
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        frames = self._sample_frames(cap, total)
        ratios = [self.face_area_ratio_on_frame(bgr) for bgr in frames]
        cap.release()
        if not ratios:
            return {"face_ratio_max": 0.0, "face_ratio_mean": 0.0, "frames_used": 0}
        return {
            "face_ratio_max": float(np.max(ratios)),
            "face_ratio_mean": float(np.mean(ratios)),
            "frames_used": len(ratios),
        }
