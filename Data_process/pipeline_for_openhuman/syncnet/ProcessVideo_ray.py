import cv2
from detectors import S3FD
from decord import VideoReader
from scenedetect import VideoManager, SceneManager
from scenedetect.stats_manager import StatsManager
from scenedetect.detectors import ContentDetector
import os
import numpy as np
from scipy.interpolate import interp1d
from SyncNetInstance import *
import soundfile as sf
import json
from scipy.io import wavfile
import pandas as pd
import ray
import csv
import librosa
from copy import deepcopy

parser = argparse.ArgumentParser(description="Process videos for face tracking and synchronization.")
############
parser.add_argument('--csv_path', type=str, default='/mnt/cfs/shanhai/lihaoran/Data_process/pipeline_for_openhuman/tmp/inference_ray/0919_openhuman_one_human_all.csv', help='the csv file contains video files from mos.')
parser.add_argument('--human_voice_path',  type=str, default='/mnt/cfs/shanhai/lihaoran/Data_process/data_audio_train/0919_openhuman_one_human_all/record_path',  help='path of segmented and enhanced audio record')
############
parser.add_argument('--is_local', default=False)
parser.add_argument('--temp_dir', type=str, default='/mnt/cfs/shanhai/lihaoran/Data_process/pipeline_for_openhuman/tmp')
# parser.add_argument('--facedet_scale',  type=float, default=0.2, help='Scale factor for face detection')
parser.add_argument('--crop_scale',     type=float, default=0.40, help='Scale bounding box')
parser.add_argument('--initial_model', type=str, default='/mnt/cfs/shanhai/lihaoran/Data_process/pipeline_for_openhuman/syncnet/ClipValidation/data/syncnet_v2.model', help='Path to the SyncNet model.')
parser.add_argument('--min_track', type=int, default=20, help='Minimum track length')
parser.add_argument('--batch_size', type=int, default=1, help='')
parser.add_argument('--vshift', type=int, default=10, help='')
parser.add_argument('--frame_rate', type=int, default=25, help='')
parser.add_argument('--num_failed_det', type=int, default=25,   help='Number of missed detections allowed before tracking is stopped')
parser.add_argument('--min_face_size',  type=int, default=100,  help='Minimum face size in pixels')
parser.add_argument('--max_offset',  type=int, default=6,  help='Max Video-Audio offset')
parser.add_argument('--min_offset',  type=int, default=-6,  help='Min Video-Audio offset')
parser.add_argument('--min_confidence',  type=int, default=1.0,  help='Minimum confidence value')
############
parser.add_argument('--ray_log',  type=str, default='/mnt/cfs/shanhai/lihaoran/Data_process/pipeline_for_openhuman/tmp/processVideo_ray/0919_openhuman_one_human_all/',  help='log file of video judgement')
parser.add_argument('--face_record',  type=str, default='/mnt/cfs/shanhai/lihaoran/Data_process/data_audio_train/0919_openhuman_one_human_all/face_record',  help='path of face_detection jsonl file saved')

opt = parser.parse_args()

def inference_faces(DET, frames):
    dets = []
    for fidx, frame in enumerate(frames):
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        bboxes = DET.detect_faces(frame_rgb, conf_th=0.9, scales=[0.2])
        dets.append([{
            'frame': fidx,
            'bbox': bbox[:-1].tolist(),
            'conf': bbox[-1]
        } for bbox in bboxes])
    return dets

def convert_to_avi(opt, video_path):
    """Convert video to AVI format for scene detection"""
    os.makedirs(opt.temp_dir, exist_ok=True)
    output_path = os.path.join(opt.temp_dir, os.path.basename(video_path).split(".")[0] + ".avi")
    try:
        os.system(f'ffmpeg -i {video_path} -c:v mjpeg {output_path}')
        return output_path
    except Exception as e:
        print(f"Error converting video to AVI: {str(e)}")
        return None

def cleanup_temp_dir(opt):
    """Clean up temporary directory"""
    try:
        for file in os.listdir(opt.temp_dir):
            file_path = os.path.join(opt.temp_dir, file)
            if os.path.isfile(file_path):
                os.unlink(file_path)
    except Exception as e:
        print(f"Error cleaning up temp directory: {str(e)}")

def scene_detection(avi_path, content_detector):
    """Detect scenes in video using PySceneDetect"""
    try:
        video_manager = VideoManager([avi_path])
        stats_manager = StatsManager()
        scene_manager = SceneManager(stats_manager)
        scene_manager.add_detector(content_detector)
        
        base_timecode = video_manager.get_base_timecode()
        video_manager.set_downscale_factor()
        video_manager.start()
        
        scene_manager.detect_scenes(frame_source=video_manager)
        scene_list = scene_manager.get_scene_list(base_timecode)
        
        if scene_list == []:
            scene_list = [(video_manager.get_base_timecode(), video_manager.get_current_timecode())]
        
        print(f'{avi_path} - scenes detected {len(scene_list)}')
        return scene_list
        
    except Exception as e:
        print(f"Error in scene detection: {str(e)}")
        return []
    
def bb_intersection_over_union(boxA, boxB):
  
  xA = max(boxA[0], boxB[0])
  yA = max(boxA[1], boxB[1])
  xB = min(boxA[2], boxB[2])
  yB = min(boxA[3], boxB[3])
 
  interArea = max(0, xB - xA) * max(0, yB - yA)
 
  boxAArea = (boxA[2] - boxA[0]) * (boxA[3] - boxA[1])
  boxBArea = (boxB[2] - boxB[0]) * (boxB[3] - boxB[1])
 
  iou = interArea / float(boxAArea + boxBArea - interArea)
 
  return iou
    
def track_shot(scenefaces, opt):

  iouThres  = 0.5     # Minimum IOU between consecutive face detections
  tracks    = []

  while True:
    track = []
    for framefaces in scenefaces:
      for face in framefaces:
        if track == []:
          track.append(face)
          framefaces.remove(face)
        elif face['frame'] - track[-1]['frame'] <= opt.num_failed_det:
          iou = bb_intersection_over_union(face['bbox'], track[-1]['bbox'])
          if iou > iouThres:
            track.append(face)
            framefaces.remove(face)
            continue
        else:
          break

    if track == []:
      break
    elif len(track) > opt.min_track:
      framenum = np.array([ f['frame'] for f in track ])
      bboxes = np.array([np.array(f['bbox']) for f in track])

      frame_i = np.arange(framenum[0],framenum[-1]+1)

      bboxes_i = []
      for ij in range(0,4):
        interpfn  = interp1d(framenum, bboxes[:,ij])
        bboxes_i.append(interpfn(frame_i))
      bboxes_i  = np.stack(bboxes_i, axis=1)

      if max(np.mean(bboxes_i[:,2]-bboxes_i[:,0]), np.mean(bboxes_i[:,3]-bboxes_i[:,1])) > opt.min_face_size:
        tracks.append({'frame':frame_i,'bbox':bboxes_i})
  return tracks

# NEW: 统一把 status 转成 int（"valid"→1；"invalid"/"fail"/"error"→0）
def _norm_status(v):
    if isinstance(v, (list, tuple)):
        v = v[0] if v else 0
    if isinstance(v, str):
        s = v.strip().lower()
        if s in {"valid", "ok", "success", "true", "1"}:
            return 1
        if s in {"invalid", "fail", "error", "false", "0"}:
            return 0
        try:
            return int(float(s))
        except Exception:
            return 0
    try:
        return int(v)
    except Exception:
        return 0

def crop_video(frames, track, opt):
    """Crop faces from frames array based on track information"""
    cropped_frames = []
    for frame_idx, bbox in zip(track['frame'], track['bbox']):
        if frame_idx >= len(frames):
            continue
            
        frame = frames[frame_idx]
        cs = opt.crop_scale
        bs = max((bbox[3] - bbox[1]), (bbox[2] - bbox[0])) / 2
        bsi = int(bs * (1 + 2 * cs))

        # Pad frame
        padded = np.pad(frame, ((bsi, bsi), (bsi, bsi), (0, 0)), 
                      'constant', constant_values=110)

        # Crop face region
        my = (bbox[1] + bbox[3])/2 + bsi
        mx = (bbox[0] + bbox[2])/2 + bsi
        face = padded[int(my - bs):int(my + bs * (1 + 2 * cs)),
                     int(mx - bs * (1 + cs)):int(mx + bs * (1 + cs))]

        # Resize to required dimensions
        face_resized = cv2.resize(face, (224, 224))
        cropped_frames.append(face_resized)

    return np.array(cropped_frames)

def _video_id_from_path(video_path: str) -> str:
    return os.path.realpath(video_path)


def _as_col(v):
    if isinstance(v, np.ndarray):
        return v
    if isinstance(v, list):
        return np.asarray(v)
    return np.asarray([v])

def _ensure_result_fields(item):
    # status 统一成标量整型（避免之前的 int64 vs string）
    v = item.get("status", 0)
    if isinstance(v, (list, tuple)):
        v = v[0] if v else 0
    try:
        item["status"] = int(v) if not (isinstance(v, str) and v.strip().lower() == "valid") else 1
    except Exception:
        item["status"] = 0

    if "offset" not in item:
        item["offset"] = [None]
    if "conf" not in item:
        item["conf"] = [None]
    return item

def _to_scalar_or_str(v):
    # numpy 标量
    if isinstance(v, (np.generic,)):
        return v.item()
    # ndarray
    if isinstance(v, np.ndarray):
        if v.ndim == 0:
            return v.item()
        if v.size == 1:
            e = v.reshape(-1)[0]
            return e.item() if isinstance(e, np.generic) else e
        # 多元素 -> JSON 字符串（CSV 只能接收 1D 标量）
        try:
            return json.dumps(v.tolist(), ensure_ascii=False)
        except Exception:
            return str(v.tolist())
    # list/tuple
    if isinstance(v, (list, tuple)):
        if len(v) == 1:
            return _to_scalar_or_str(v[0])
        try:
            return json.dumps(v, ensure_ascii=False)
        except Exception:
            return str(v)
    # dict -> JSON 字符串
    if isinstance(v, dict):
        try:
            return json.dumps(v, ensure_ascii=False)
        except Exception:
            return str(v)
    # bytes -> utf-8
    if isinstance(v, (bytes, bytearray)):
        return v.decode("utf-8", "ignore")
    # 其它非常规对象（比如 Exception） -> str
    try:
        # 基本类型 (int/float/str/bool/None) 原样返回
        _ = v if (v is None or isinstance(v, (int, float, str, bool))) else None
        return v if _ is None else _
    except Exception:
        return str(v)

def _arrow_safe_item(item: dict):
    # 对 item 的所有字段做一次“可写 CSV”化
    safe = {}
    for k, v in item.items():
        vv = _to_scalar_or_str(v)
        # 强行把 offset/conf/status 变成数值标量（若能转的话）
        if k in ("offset", "conf"):
            try:
                vv = float(vv) if vv is not None and vv != "" else None
            except Exception:
                vv = None
        elif k == "status":
            try:
                vv = int(vv)
            except Exception:
                vv = 0
        safe[k] = vv
    return safe



def extract_track_audio(audio_data, track, frame_rate):
    """Extract audio segment for a specific face track"""
    if audio_data is None:
        return None
    sample_rate = 16000
    # Calculate time indices from frames
    audiostart = (track['frame'][0]) / frame_rate
    audioend = (track['frame'][-1] + 1) / frame_rate

    # Convert to sample indices and select the segment
    start_sample = int(audiostart * sample_rate)
    end_sample = int(audioend * sample_rate)
    selected_audio = audio_data[start_sample:end_sample]
    return selected_audio

def cleanup_temp_dir(temp_dir):
    """Clean up temporary directory"""
    try:
        for file in os.listdir(temp_dir):
            file_path = os.path.join(temp_dir, file)
            if os.path.isfile(file_path):
                os.unlink(file_path)
    except Exception as e:
        print(f"Error cleaning up temp directory: {str(e)}")

def _row(loca_path_a100, video_id, offset, conf, status):
        def _f(x):
            if x is None: return None
            try: return float(x)
            except: return None
        def _i(x):
            try: return int(x)
            except: return 0
        return {
            "loca_path_a100": str(loca_path_a100) if loca_path_a100 is not None else None,
            "video_id": str(video_id) if video_id is not None else None,
            "offset": _f(offset),
            "conf": _f(conf),
            "status": _i(status),
        }
        
class Worker:
    def __init__(self):
        """Initialize models"""

        # Initialize face detector
        self.detector = S3FD("cuda")
        
        # Initialize SyncNet
        self.syncnet = SyncNetInstance()
        self.syncnet.loadParameters(opt.initial_model)
        
        # Initialize content detector for scene detection
        #self.content_detector = ContentDetector()
        
    def __call__(self, item):
        """Process video and return sync results."""
        video_path = item['loca_path_a100']
        # status = _norm_status(item.get('status', 0))
        item.setdefault('offset', None)
        item.setdefault('conf', None)
        item.setdefault('face_jsonl_path', None)
        item['status'] = 0

        try:
            opt.reference = os.path.basename(video_path).split(".")[0]
            
            # 若已有该视频的人脸结果 jsonl，直接跳过
            if hasattr(opt, 'face_record') and opt.face_record:
                face_result_file = os.path.join(opt.face_record, f"{opt.reference}.jsonl")
                if os.path.isfile(face_result_file) and os.path.getsize(face_result_file) > 0:
                    item['status'] = 1
                    item['face_jsonl_path'] = face_result_file
                    return _arrow_safe_item(item)
                    # return _row(video_path, _video_id_from_path(video_path), None, None, 1)

            video_id = _video_id_from_path(video_path)
            parentdir1 = os.path.basename(os.path.dirname(video_path))
            print('succussfully load video!!', video_path)
            vr = VideoReader(video_path)
            frames = vr.get_batch(range(len(vr))).asnumpy()
            faces = inference_faces(self.detector, frames)
            faces_for_dump = deepcopy(faces)
            faces_for_track = deepcopy(faces)

            # Convert video and detect scenes
            #avi_video = convert_to_avi(opt, video_path)
            #scene = scene_detection(avi_video, self.content_detector)

            # Initialize tracking variables
            alltracks = []
            vidtracks = []

            # Read audio
            audio_path = os.path.join(opt.human_voice_path, parentdir1, f"{opt.reference}_SE48K.wav")
            #sample_rate, audio_data = wavfile.read(audio_path)
            audio_data, sample_rate = librosa.load(audio_path, sr=16000)
            # Process track frames
            if len(faces) >= opt.min_track:
                alltracks.extend(track_shot(faces_for_track, opt))
            
            # Process each track
            for ii, track in enumerate(alltracks):
                vidtracks = crop_video(frames, track, opt)
                track_audio = extract_track_audio(audio_data, track, opt.frame_rate)
                # Evaluate sync
                offset, conf, dist = self.syncnet.evaluate(
                    opt,
                    video_frames=vidtracks,
                    audio_data=track_audio
                )
                valid = (opt.min_offset <= offset <= opt.max_offset and conf >= opt.min_confidence)
                if valid:
                    item['offset'] = offset
                    item['conf'] = conf
                    item['status'] = 1

                    # Save face detection results if needed
                    if hasattr(opt, 'face_record'):
                        os.makedirs(opt.face_record, exist_ok=True)
                        face_result_file = os.path.join(opt.face_record, f"{opt.reference}.jsonl")
                        with open(face_result_file, 'w', encoding='utf-8') as f:
                            for fi, frame_faces in enumerate(faces_for_dump):
                                serializable = []
                                for ff in frame_faces:
                                    bbox = ff.get('bbox', None)
                                    score = ff.get('score', None)
                                    serializable.append({
                                        'bbox': [int(bbox[0]), int(bbox[1]), int(bbox[2]), int(bbox[3])] if bbox else None,
                                        'score': float(score) if score is not None else None,
                                        **{k: v for k, v in ff.items() if k not in ('bbox', 'score')}
                                    })
                                json.dump({'video_id': video_id, 'frame_index': int(fi), 'faces': serializable},
                                        f, ensure_ascii=False)
                                f.write("\n")
                        item['face_jsonl_path'] = face_result_file
                    
                else:
                    item['offset'] = offset
                    item['conf'] = conf
                    item['status'] = 0
                print(item)

        except Exception as e:
            print(f"Unexpected error processing video {video_path}: {str(e)}")
            item['status'] = 0
            return _arrow_safe_item(item)
            # return _row(video_path, video_id, None, None, 0) 

        
        return _arrow_safe_item(item)
        # return _row(video_path, video_id, float(offset), float(conf), 1)


if opt.is_local:

    samples = list(csv.DictReader(open(opt.csv_path, "r", encoding="utf-8-sig")))
    worker = Worker()
    for item in samples:
        worker(item)
else:
    os.makedirs(opt.ray_log,exist_ok=True)
    samples = ray.data.read_csv(opt.csv_path)
    results = samples.map(
        Worker,
        num_gpus=0.5,
        concurrency=16,
    )

results.write_csv(opt.ray_log)