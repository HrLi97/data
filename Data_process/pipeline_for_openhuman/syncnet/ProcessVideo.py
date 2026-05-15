from detectors import S3FD
import cv2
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

parser = argparse.ArgumentParser(description="Process videos for face tracking and synchronization.")
parser.add_argument('--csv_path', type=str, default='/home/ubuntu/MyFiles/ruidi/DataProcess/video_2.csv', help='the csv file contains video files from mos.')
#parser.add_argument('--video_path', type=str, default='/home/ubun/MyFiles/ruidi/syncnet_python/processvideo/不吃蒲萄_2024-09-19_22-28-00_003_23584-24079_trimmed.mp4')
#parser.add_argument('--audio_path', type=str, default='/home/ubuntu/MyFiles/ruidi/syncnet_python/processvideo/不吃蒲萄_2024-09-19_22-28-00_003_23584-24079_trimmed.wav')
parser.add_argument('--temp_dir', type=str, default='/home/ubuntu/MyFiles/ruidi/syncnet_python/temp')
# parser.add_argument('--facedet_scale',  type=float, default=0.2, help='Scale factor for face detection')
parser.add_argument('--crop_scale',     type=float, default=0.40, help='Scale bounding box')
parser.add_argument('--initial_model', type=str, default='/home/ubuntu/MyFiles/ruidi/ClipValidation/data/syncnet_v2.model', help='Path to the SyncNet model.')
parser.add_argument('--min_track', type=int, default=20, help='Minimum track length')
parser.add_argument('--batch_size', type=int, default=1, help='')
parser.add_argument('--vshift', type=int, default=10, help='')
parser.add_argument('--frame_rate', type=int, default=25, help='')
parser.add_argument('--num_failed_det', type=int, default=25,   help='Number of missed detections allowed before tracking is stopped')
parser.add_argument('--min_face_size',  type=int, default=100,  help='Minimum face size in pixels')
parser.add_argument('--max_offset',  type=int, default=5,  help='Max Video-Audio offset')
parser.add_argument('--min_offset',  type=int, default=-5,  help='Min Video-Audio offset')
parser.add_argument('--min_confidence',  type=int, default=1.0,  help='Minimum confidence value')
parser.add_argument('--record_path',  type=str, default='/home/ubuntu/MyFiles/ruidi/log/final.csv',  help='log file of video judgement')
parser.add_argument('--human_voice_path',  type=str, default='/home/ubuntu/MyFiles/ruidi/human_voice',  help='path of segmented and enhanced audio record')
parser.add_argument('--face_record',  type=str, default='/home/ubuntu/MyFiles/ruidi/face_record',  help='path of face_detection jsonl file saved')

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

class Worker:
    def __init__(self):
        """Initialize models and configurations."""
        # if opt is None:
        #     parser = argparse.ArgumentParser()
        #     parser.add_argument('--csv_path', type=str, default='/home/ubuntu/MyFiles/ruidi/ClipValidation/test_video/checkvideo_1216.csv', help='the csv file contains video files from mos.')
        #     #parser.add_argument('--video_path', type=str, default='/home/ubuntu/MyFiles/ruidi/syncnet_python/processvideo/不吃蒲萄_2024-09-19_22-28-00_003_23584-24079_trimmed.mp4')
        #     #parser.add_argument('--audio_path', type=str, default='/home/ubuntu/MyFiles/ruidi/syncnet_python/processvideo/不吃蒲萄_2024-09-19_22-28-00_003_23584-24079_trimmed.wav')
        #     parser.add_argument('--temp_dir', type=str, default='/home/ubuntu/MyFiles/ruidi/syncnet_python/temp')
        #     # parser.add_argument('--facedet_scale',  type=float, default=0.2, help='Scale factor for face detection')
        #     parser.add_argument('--crop_scale',     type=float, default=0.40, help='Scale bounding box')
        #     parser.add_argument('--initial_model', type=str, default='/home/ubuntu/MyFiles/ruidi/ClipValidation/data/syncnet_v2.model', help='Path to the SyncNet model.')
        #     parser.add_argument('--min_track', type=int, default=20, help='Minimum track length')
        #     parser.add_argument('--batch_size', type=int, default=1, help='')
        #     parser.add_argument('--vshift', type=int, default=10, help='')
        #     parser.add_argument('--frame_rate', type=int, default=25, help='')
        #     parser.add_argument('--num_failed_det', type=int, default=25,   help='Number of missed detections allowed before tracking is stopped')
        #     parser.add_argument('--min_face_size',  type=int, default=100,  help='Minimum face size in pixels')
        #     parser.add_argument('--max_offset',  type=int, default=5,  help='Max Video-Audio offset')
        #     parser.add_argument('--min_offset',  type=int, default=-5,  help='Min Video-Audio offset')
        #     #parser.add_argument('--min_confidence',  type=int, default=1.5,  help='Minimum confidence value')
        #     parser.add_argument('--record_path',  type=str, default='/home/ubuntu/user_space/fanruidi/log',  help='log file of video judgement')
        #     parser.add_argument('--human_voice_path',  type=str, default='/home/ubuntu/user_space/fanruidi/human_voice',  help='path of segmented and enhanced audio record')
        #     parser.add_argument('--face_record',  type=str, default='/home/ubuntu/user_space/fanruidi/face_record',  help='path of face_detection jsonl file saved')
        #     opt = parser.parse_args([])
        # if isinstance(opt, dict):
        #     opt = argparse.Namespace(**opt)
        
        # self.opt = opt
        # Initialize face detector
        self.detector = S3FD("cuda")
        
        # Initialize SyncNet
        self.syncnet = SyncNetInstance()
        self.syncnet.loadParameters(opt.initial_model)
        
        # Initialize content detector for scene detection
        #self.content_detector = ContentDetector()

    def __call__(self, item):
        """Process video and return sync results."""
        try:
            # Read video frames
            video_path = item['http_url']
            opt.reference = os.path.basename(video_path).split(".")[0]
            print('succussfully load video!!', video_path)
            vr = VideoReader(video_path)
            frames = vr.get_batch(range(len(vr))).asnumpy()

            faces = inference_faces(self.detector, frames)

            # Save face detection results if needed
            if hasattr(opt, 'face_record'):
                os.makedirs(opt.face_record, exist_ok=True)
                face_result_file = os.path.join(
                    opt.face_record,
                    f"{opt.reference}.jsonl"
                )
                with open(face_result_file, 'w') as f:
                    for frame_faces in faces:
                        result = {
                            'video_id': opt.reference,
                            'faces': frame_faces
                        }
                        json.dump(result, f)
            
            # Convert video and detect scenes
            #avi_video = convert_to_avi(opt, video_path)
            #scene = scene_detection(avi_video, self.content_detector)
            
            # Initialize tracking variables
            alltracks = []
            vidtracks = []
            
            # Read audio
            audio_path = os.path.join(opt.human_voice_path, f"{opt.reference}.wav")
            sample_rate, audio_data = wavfile.read(audio_path)
            
            # Process track frames
            if len(faces) >= opt.min_track:
                alltracks.extend(track_shot(faces, opt))
            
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
                
                valid = (opt.min_offset < offset < opt.max_offset and conf >= opt.min_confidence)
                if valid:
                    item['offset'] = offset
                    item['conf'] = conf
                    item['status'] = [1]
                else:
                    item['offset'] = offset
                    item['conf'] = conf
                    item['status'] = [0]
                    
                    # # Store results
                    # result = {
                    #     'videoname': opt.reference,
                    #     'offset': offset,
                    #     #'confidence': conf,
                    #     'valid': valid
                    # }
                    # results.append(result)

            #cleanup_temp_dir(opt.temp_dir)
            
        except Exception as e:
            print(f"Unexpected error processing video {video_path}: {str(e)}")
            item['status'] = [0]
        return item

processor = Worker()
df = pd.read_csv(opt.csv_path)
results = []

for idx, item in df.iterrows():
    result = processor(item)
    results.append(result)

results_df = pd.DataFrame(results)
results_df.to_csv(opt.record_path, index=False)
print(f"Results saved successfully to {opt.record_path}")


# dataset = ray.data.read_csv(opt.csv_path)
# print(f"Found {dataset.count()} videos to process")
#  # Process videos using Ray
# results = dataset.map_batches(
#     Worker,
#     num_gpus=0.5,  # Adjust based on your needs
#     batch_size=1,
#     concurrency=32
# )

# # # Save results
# results.write_csv(opt.record_path)