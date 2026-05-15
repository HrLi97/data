# import os
# import numpy as np
# from scipy.interpolate import interp1d
# from decord import VideoReader
# import cv2
# from detectors import S3FD
# from scenedetect.stats_manager import StatsManager
# from scenedetect.detectors import ContentDetector
# import json
# import soundfile as sf
# from SyncNetInstance import *
# import pandas as pd
# from scenedetect import VideoManager, SceneManager

# def inference_faces(frames, opt):
#     DET = S3FD("cuda")
#     dets = []
#     for fidx, frame in enumerate(frames):
#         frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
#         bboxes = DET.detect_faces(frame_rgb, conf_th=0.9, scales=[opt.facedet_scale])
#         dets.append([{
#             'frame': fidx,
#             'bbox': bbox[:-1].tolist(),
#             'conf': bbox[-1]
#         } for bbox in bboxes])
#     return dets

# def scene_detection(avi_path, content_detector):
#     """Detect scenes in video using PySceneDetect"""
#     try:
#         video_manager = VideoManager([avi_path])
#         stats_manager = StatsManager()
#         scene_manager = SceneManager(stats_manager)
#         scene_manager.add_detector(content_detector)
        
#         base_timecode = video_manager.get_base_timecode()
#         video_manager.set_downscale_factor()
#         video_manager.start()
        
#         scene_manager.detect_scenes(frame_source=video_manager)
#         scene_list = scene_manager.get_scene_list(base_timecode)
        
#         if scene_list == []:
#             scene_list = [(video_manager.get_base_timecode(), video_manager.get_current_timecode())]
        
#         print(f'{avi_path} - scenes detected {len(scene_list)}')
#         return scene_list
        
#     except Exception as e:
#         print(f"Error in scene detection: {str(e)}")
#         return []

# def track_shot(face_dets, opt):
#     iouThres = 0.5
#     tracks = []
#     while True:
#         track = []
#         for frame_idx, frame_faces in enumerate(face_dets):
#             for face in frame_faces:
#                 if not track:
#                     track.append(face)
#                     frame_faces.remove(face)
#                 elif face['frame']-track[-1]['frame'] <= opt.num_failed_det:
#                     iou = bb_intersection_over_union(face['bbox'], track[-1]['bbox'])
#                     if iou > iouThres:
#                         track.append(face)
#                         frame_faces.remove(face)
#                         continue
#                 else:
#                     break
        
#         if not track:
#             break

#         elif len(track) > opt.min_track:
#             tracks.append(interpolate_track(track))
#     return tracks

# def crop_track(frames, track, opt):
#     cropped_frames = []
#     for frame_idx, bbox in zip(track['frame'], track['bbox']):
#         frame = frames[frame_idx]
#         cs = opt.crop_scale
#         bs = max((bbox[3] - bbox[1]), (bbox[2] - bbox[0])) / 2
#         bsi = int(bs * (1 + 2 * cs))

#         # Pad frame
#         padded = np.pad(frame, ((bsi, bsi), (bsi, bsi), (0, 0)), 
#                       'constant', constant_values=110)

#         # Crop face region
#         my = (bbox[1] + bbox[3])/2 + bsi
#         mx = (bbox[0] + bbox[2])/2 + bsi
#         face = padded[int(my - bs):int(my + bs * (1 + 2 * cs)),
#                      int(mx - bs * (1 + cs)):int(mx + bs * (1 + cs))]

#         # Resize to required dimensions
#         face_resized = cv2.resize(face, (224, 224))
#         cropped_frames.append(face_resized)

#     return np.array(cropped_frames)

# def extract_track_audio(audio_data, track, opt):
#     """Extract audio segment for a specific face track"""
#     if audio_data is None:
#         return None

#     # Calculate start and end samples
#     sample_rate = 16000
#     start_sample = int(track['frame'][0] / opt.frame_rate * sample_rate)
#     end_sample = int(track['frame'][-1] / opt.frame_rate * sample_rate)

#     # Ensure we don't exceed audio length
#     end_sample = min(end_sample, len(audio_data))

#     if start_sample >= end_sample:
#         return None

#     return audio_data[start_sample:end_sample]

# def bb_intersection_over_union(boxA, boxB):
#     xA = max(boxA[0], boxB[0])
#     yA = max(boxA[1], boxB[1])
#     xB = min(boxA[2], boxB[2])
#     yB = min(boxA[3], boxB[3])
#     interArea = max(0, xB - xA) * max(0, yB - yA)
#     boxAArea = (boxA[2] - boxA[0]) * (boxA[3] - boxA[1])
#     boxBArea = (boxB[2] - boxB[0]) * (boxB[3] - boxB[1])
#     return interArea / float(boxAArea + boxBArea - interArea)

# def interpolate_track(track):
#     framenum = np.array([f['frame'] for f in track])
#     bboxes = np.array([np.array(f['bbox']) for f in track])
#     frame_i = np.arange(framenum[0], framenum[-1] + 1)

#     bboxes_i = []
#     for ij in range(4):
#         interpfn = interp1d(framenum, bboxes[:, ij])
#         bboxes_i.append(interpfn(frame_i))

#     return {
#         'frame': frame_i,
#         'bbox': np.stack(bboxes_i, axis=1)
#     }

# def convert_to_avi(video_path, temp_dir):
#     """Convert video to AVI format for scene detection"""
#     os.makedirs(temp_dir, exist_ok=True)
#     output_path = os.path.join(temp_dir, os.path.basename(video_path).split(".")[0] + ".avi")
#     try:
#         os.system(f'ffmpeg -i {video_path} -c:v mjpeg {output_path}')
#         return output_path
#     except Exception as e:
#         print(f"Error converting video to AVI: {str(e)}")
#         return None

# def cleanup_temp_dir(temp_dir):
#     """Clean up temporary directory"""
#     try:
#         for file in os.listdir(temp_dir):
#             file_path = os.path.join(temp_dir, file)
#             if os.path.isfile(file_path):
#                 os.unlink(file_path)
#     except Exception as e:
#         print(f"Error cleaning up temp directory: {str(e)}")



# def process_video(video_path, opt, content_detector):
#     try:
#         opt.reference = os.path.basename(video_path).split(".")[0]
#         opt.videofile = video_path
#         temp_dir = os.path.join(opt.record_path, "temp_avi")
#         results = {
#             'videofile': video_path,
#             'status': 'success',
#             'valid_tracks': [],
#             'error':None
#         }
#         try:
#             vr = VideoReader(video_path)
#             frames = vr.get_batch(range(len(vr))).asnumpy()
#         except Exception as e:
#             return _create_error_result(video_path, f"Error reading video: {str(e)}")
        
#         try:
#             faces = inference_faces(frames, opt)
#             if all(not face for face in faces):
#                 return _create_error_result(video_path, "No faces detected")
#             try:
#                 if hasattr(opt, 'face_record'):
#                     os.makedirs(opt.face_record, exist_ok=True)
#                     face_result_file = os.path.join(
#                         opt.face_record,
#                         f"{opt.reference}.jsonl"
#                     )

#                     with open(face_result_file, 'w') as f:
#                         for frame_faces in faces:
#                             result = {
#                                 'video_id': opt.reference,
#                                 'faces': frame_faces
#                             }
#                             json.dump(result, f)
            
#             except Exception as e:
#                 print(f"Error saveing face detection results for {video_path}")
#         except Exception as e:
#             return _create_error_result(video_path, f"Error detecting faces: {str(e)}")
        
#         try:
#             # Convert video to AVI for scene detection
#             avi_path = convert_to_avi(video_path, temp_dir)
#             if not avi_path:
#                 return _create_error_result(video_path, "Failed to convert video to AVI format")
            
#             # Use the AVI file for scene detection
#             scenes = scene_detection(avi_path, content_detector)
#             if not scenes:
#                 return _create_error_result(video_path, 'No scenes detected')
            
#             # Clean up the temporary AVI file
#             cleanup_temp_dir(temp_dir)
            
#         except Exception as e:
#             # Clean up in case of error
#             cleanup_temp_dir(temp_dir)
#             return _create_error_result(video_path, f"Error detecting scenes: {str(e)}")
        
#         try:
#             alltracks = []
#             for shot in scenes:
#                 if shot[1] - shot[0] >= opt.min_track:
#                     alltracks.extend(track_shot(faces[shot[0]:shot[1]], frames[shot[0]:shot[1]]))
#         except Exception as e:
#             return _create_error_result(video_path, f"Error tracking faces: {str(e)}")
        
#         audio_file = os.path.join(opt.human_voice_path, f"{opt.reference}.wav")
#         try:
#             audio_data, _ = sf.read(audio_file)
#         except Exception as e:
#             return _create_error_result(video_path, f"Error loading audio file: {str(e)}")
        
#         for track_idx, track in enumerate(alltracks):
#             try:
#                 face_frames = crop_track(frames, track, opt)
#                 track_audio = extract_track_audio(audio_data, track, opt)

#                 if track_audio is not None:
#                     offset, conf, dist = syncnet.evaluate(
#                         opt,
#                         video_frames = face_frames,
#                         audio_data = track_audio
#                     )
                    
#                     track_result = {
#                         'track_id': track_idx,
#                         'offset': offset,
#                         'confidence': conf,
#                         'distance': dist,
#                         'valid': (opt.min_offset <= offset <= opt.max_offset and conf >= opt.min_confidence)
#                     }
#                     results['valid_tracks'].append(track_result)
#             except Exception as e:
#                 print(f"Error processing track {track_idx} in video {video_path}: {str(e)}")
#                 continue

#         return results
    
#     except Exception as e:
#         return _create_error_result(video_path, str(e))

# def _create_error_result(videofile, error_message):
#     return{
#         'videofile': videofile,
#         'status': 'error',
#         'error': error_message,
#         'valid_tracks': []
#     }

# def main():
#     parser = argparse.ArgumentParser(description="Process videos for face tracking and synchronization.")
#     parser.add_argument('--csv_path', type=str, default='/home/ubuntu/MyFiles/ruidi/ClipValidation/test_video/test.csv', help='the csv file contains video files from mos.')
#     parser.add_argument('--facedet_scale',  type=float, default=0.2, help='Scale factor for face detection')
#     parser.add_argument('--crop_scale',     type=float, default=0.40, help='Scale bounding box')
#     parser.add_argument('--initial_model', type=str, default='/home/ubuntu/MyFiles/ruidi/ClipValidation/data/syncnet_v2.model', help='Path to the SyncNet model.')
#     parser.add_argument('--min_track', type=int, default=20, help='Minimum track length')
#     parser.add_argument('--batch_size', type=int, default=1, help='')
#     parser.add_argument('--vshift', type=int, default=10, help='')
#     parser.add_argument('--frame_rate', type=int, default=25, help='')
#     parser.add_argument('--num_failed_det', type=int, default=25,   help='Number of missed detections allowed before tracking is stopped')
#     parser.add_argument('--min_face_size',  type=int, default=100,  help='Minimum face size in pixels')
#     parser.add_argument('--max_offset',  type=int, default=5,  help='Max Video-Audio offset')
#     parser.add_argument('--min_offset',  type=int, default=-5,  help='Max Video-Audio offset')
#     parser.add_argument('--min_confidence',  type=int, default=1.5,  help='Minimum confidence value')
#     parser.add_argument('--record_path',  type=str, default='/home/ubuntu/MyFiles/ruidi/ClipValidation/log',  help='path of videos record')
#     parser.add_argument('--human_voice_path',  type=str, default='/home/ubuntu/MyFiles/ruidi/ClipValidation/human_voice',  help='path of valid videos record')
#     parser.add_argument('--face_record',  type=str, default='/home/ubuntu/MyFiles/ruidi/ClipValidation/face_record',  help='path of valid videos record')

#     opt = parser.parse_args()

#     # Load models
#     #DET = S3FD("cuda")
#     #print("finishi loading face detection model!")
#     content_detector = ContentDetector()
#     print("finishi loading scene detection model!")
#     #syncnet = SyncNetInstance()
#     #syncnet.loadParameters(opt.initial_model)
#     #print("finishi loading SyncNet model!")
#     #print("All models loaded sucessfully!")

#     df = pd.read_csv(opt.csv_path)
#     simplified_results = []
#     for _, row in df.iterrows():
#         video_path = row['http_url']
#         #DET, syncnet
#         result = process_video(video_path, opt, content_detector)
#         # Simplify the result structure
#         simplified_result = {
#             'file_name': os.path.basename(video_path),
#             'status': result['status'] == 'success',
#             'failed_step': result['error'] if result['status'] != 'success' else None
#         }
        
#         # Add offset and confidence only if processing was successful
#         if result['status'] == 'success' and result['valid_tracks']:
#             simplified_result['offset'] = result['valid_tracks'][0]['offset']
#             simplified_result['confidence'] = result['valid_tracks'][0]['confidence']
#         else:
#             simplified_result['offset'] = None
#             simplified_result['confidence'] = None
            
#         simplified_results.append(simplified_result)

#     # save results
#     output_file = os.path.join(opt.record_path, 'processing_results.csv')
#     pd.DataFrame(simplified_results).to_csv(output_file, index=False)

# if __name__ == '__main__':
#     main()


import os
import numpy as np
from scipy.interpolate import interp1d
from decord import VideoReader
import cv2
from detectors import S3FD
from scenedetect.stats_manager import StatsManager
from scenedetect.detectors import ContentDetector
import json
import soundfile as sf
from SyncNetInstance import *
import pandas as pd

def inference_faces(DET, frames, opt):
    dets = []
    for fidx, frame in enumerate(frames):
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        bboxes = DET.detect_faces(frame_rgb, conf_th=0.9, scales=[opt.facedet_scale])
        dets.append([{
            'frame': fidx,
            'bbox': bbox[:-1].tolist(),
            'conf': bbox[-1]
        } for bbox in bboxes])
    return dets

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

def track_shot(face_dets, opt):
    iouThres = 0.5
    tracks = []
    while True:
        track = []
        for frame_idx, frame_faces in enumerate(face_dets):
            for face in frame_faces:
                if not track:
                    track.append(face)
                    frame_faces.remove(face)
                elif face['frame']-track[-1]['frame'] <= opt.num_failed_det:
                    iou = bb_intersection_over_union(face['bbox'], track[-1]['bbox'])
                    if iou > iouThres:
                        track.append(face)
                        frame_faces.remove(face)
                        continue
                else:
                    break
        
        if not track:
            break

        elif len(track) > opt.min_track:
            tracks.append(interpolate_track(track))
    return tracks

def crop_track(video_path, track, opt):
    cropped_frames = []
    cap = cv2.VideoCapture(video_path)
    
    # Get to first frame of track
    min_frame = min(track['frame'])
    cap.set(cv2.CAP_PROP_POS_FRAMES, min_frame)
    
    for frame_idx, bbox in zip(track['frame'], track['bbox']):
        # Skip frames if needed
        while int(cap.get(cv2.CAP_PROP_POS_FRAMES)) < frame_idx:
            cap.read()
            
        ret, frame = cap.read()
        if not ret:
            break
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

def extract_track_audio(audio_data, track, opt):
    """Extract audio segment for a specific face track"""
    if audio_data is None:
        return None

    # Calculate start and end samples
    sample_rate = 16000
    start_sample = int(track['frame'][0] / opt.frame_rate * sample_rate)
    end_sample = int(track['frame'][-1] / opt.frame_rate * sample_rate)

    # Ensure we don't exceed audio length
    end_sample = min(end_sample, len(audio_data))

    if start_sample >= end_sample:
        return None

    return audio_data[start_sample:end_sample]

def bb_intersection_over_union(boxA, boxB):
    xA = max(boxA[0], boxB[0])
    yA = max(boxA[1], boxB[1])
    xB = min(boxA[2], boxB[2])
    yB = min(boxA[3], boxB[3])
    interArea = max(0, xB - xA) * max(0, yB - yA)
    boxAArea = (boxA[2] - boxA[0]) * (boxA[3] - boxA[1])
    boxBArea = (boxB[2] - boxB[0]) * (boxB[3] - boxB[1])
    return interArea / float(boxAArea + boxBArea - interArea)

def interpolate_track(track):
    framenum = np.array([f['frame'] for f in track])
    bboxes = np.array([np.array(f['bbox']) for f in track])
    frame_i = np.arange(framenum[0], framenum[-1] + 1)

    bboxes_i = []
    for ij in range(4):
        interpfn = interp1d(framenum, bboxes[:, ij])
        bboxes_i.append(interpfn(frame_i))

    return {
        'frame': frame_i,
        'bbox': np.stack(bboxes_i, axis=1)
    }

def convert_to_avi(video_path, temp_dir):
    """Convert video to AVI format for scene detection"""
    os.makedirs(temp_dir, exist_ok=True)
    output_path = os.path.join(temp_dir, os.path.basename(video_path).split(".")[0] + ".avi")
    try:
        os.system(f'ffmpeg -i {video_path} -c:v mjpeg {output_path}')
        return output_path
    except Exception as e:
        print(f"Error converting video to AVI: {str(e)}")
        return None

def cleanup_temp_dir(temp_dir):
    """Clean up temporary directory"""
    try:
        for file in os.listdir(temp_dir):
            file_path = os.path.join(temp_dir, file)
            if os.path.isfile(file_path):
                os.unlink(file_path)
    except Exception as e:
        print(f"Error cleaning up temp directory: {str(e)}")

from scenedetect import VideoManager, SceneManager
def process_video(video_path, opt, DET, content_detector, syncnet):
    try:
        opt.reference = os.path.basename(video_path).split(".")[0]
        opt.videofile = video_path
        temp_dir = os.path.join(opt.record_path, "temp_avi")
        results = {
            'videofile': video_path,
            'status': 'success',
            'valid_tracks': [],
            'error':None
        }
        try:
            # Open video capture
            cap = cv2.VideoCapture(video_path)
            if not cap.isOpened():
                return _create_error_result(video_path, "Error opening video file")

            # Get video properties
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            
            # Process frames sequentially
            faces = []
            frame_idx = 0
            
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                    
                # Process single frame for face detection
                frame_faces = inference_faces(DET, [frame], opt)[0]  # Process single frame
                faces.append(frame_faces)
                frame_idx += 1
                
            cap.release()
            
            if len(faces) == 0 or all(not face for face in faces):
                return _create_error_result(video_path, "No faces detected")
            try:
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
            
            except Exception as e:
                print(f"Error saveing face detection results for {video_path}")
        except Exception as e:
            return _create_error_result(video_path, f"Error detecting faces: {str(e)}")
        
        try:
            # Convert video to AVI for scene detection
            avi_path = convert_to_avi(video_path, temp_dir)
            if not avi_path:
                return _create_error_result(video_path, "Failed to convert video to AVI format")
            
            # Use the AVI file for scene detection
            scenes = scene_detection(frames, content_detector)
            if not scenes:
                return _create_error_result(video_path, 'No scenes detected')
            
            # Clean up the temporary AVI file
            cleanup_temp_dir(temp_dir)
            
        except Exception as e:
            # Clean up in case of error
            cleanup_temp_dir(temp_dir)
            return _create_error_result(video_path, f"Error detecting scenes: {str(e)}")
        
        try:
            alltracks = []
            for shot in scenes:
                if shot[1] - shot[0] >= opt.min_track:
                    alltracks.extend(track_shot(faces[shot[0]:shot[1]], frames[shot[0]:shot[1]]))
        except Exception as e:
            return _create_error_result(video_path, f"Error tracking faces: {str(e)}")
        
        audio_file = os.path.join(opt.human_voice_path, f"{opt.reference}.wav")
        try:
            audio_data, _ = sf.read(audio_file)
        except Exception as e:
            return _create_error_result(video_path, f"Error loading audio file: {str(e)}")
        
        for track_idx, track in enumerate(alltracks):
            try:
                face_frames = crop_track(video_path, track, opt)
                track_audio = extract_track_audio(audio_data, track, opt)

                if track_audio is not None:
                    offset, conf, dist = syncnet.evaluate(
                        opt,
                        video_frames = face_frames,
                        audio_data = track_audio
                    )
                    
                    track_result = {
                        'track_id': track_idx,
                        'offset': offset,
                        'confidence': conf,
                        'distance': dist,
                        'valid': (opt.min_offset <= offset <= opt.max_offset and conf >= opt.min_confidence)
                    }
                    results['valid_tracks'].append(track_result)
            except Exception as e:
                print(f"Error processing track {track_idx} in video {video_path}: {str(e)}")
                continue

        return results
    
    except Exception as e:
        return _create_error_result(video_path, str(e))

def _create_error_result(videofile, error_message):
    return{
        'videofile': videofile,
        'status': 'error',
        'error': error_message,
        'valid_tracks': []
    }

def main():
    parser = argparse.ArgumentParser(description="Process videos for face tracking and synchronization.")
    parser.add_argument('--csv_path', type=str, default='/home/ubuntu/MyFiles/ruidi/ClipValidation/test_video/test.csv', help='the csv file contains video files from mos.')
    parser.add_argument('--facedet_scale',  type=float, default=0.2, help='Scale factor for face detection')
    parser.add_argument('--crop_scale',     type=float, default=0.40, help='Scale bounding box')
    parser.add_argument('--initial_model', type=str, default='/home/ubuntu/MyFiles/ruidi/ClipValidation/data/syncnet_v2.model', help='Path to the SyncNet model.')
    parser.add_argument('--min_track', type=int, default=20, help='Minimum track length')
    parser.add_argument('--batch_size', type=int, default=1, help='')
    parser.add_argument('--vshift', type=int, default=10, help='')
    parser.add_argument('--frame_rate', type=int, default=25, help='')
    parser.add_argument('--num_failed_det', type=int, default=25,   help='Number of missed detections allowed before tracking is stopped')
    parser.add_argument('--min_face_size',  type=int, default=100,  help='Minimum face size in pixels')
    parser.add_argument('--max_offset',  type=int, default=5,  help='Max Video-Audio offset')
    parser.add_argument('--min_offset',  type=int, default=-5,  help='Max Video-Audio offset')
    parser.add_argument('--min_confidence',  type=int, default=1.5,  help='Minimum confidence value')
    parser.add_argument('--record_path',  type=str, default='/home/ubuntu/MyFiles/ruidi/ClipValidation/log',  help='path of videos record')
    parser.add_argument('--human_voice_path',  type=str, default='/home/ubuntu/MyFiles/ruidi/ClipValidation/human_voice',  help='path of valid videos record')
    parser.add_argument('--face_record',  type=str, default='/home/ubuntu/MyFiles/ruidi/ClipValidation/face_record',  help='path of valid videos record')

    opt = parser.parse_args()

    # Load models
    DET = S3FD("cuda")
    print("finishi loading face detection model!")
    content_detector = ContentDetector()
    print("finishi loading scene detection model!")
    syncnet = SyncNetInstance()
    syncnet.loadParameters(opt.initial_model)
    print("finishi loading SyncNet model!")
    print("All models loaded sucessfully!")

    df = pd.read_csv(opt.csv_path)
    simplified_results = []
    for _, row in df.iterrows():
        video_path = row['http_url']
        result = process_video(video_path, opt, DET, content_detector, syncnet)
        # Simplify the result structure
        simplified_result = {
            'file_name': os.path.basename(video_path),
            'status': result['status'] == 'success',
            'failed_step': result['error'] if result['status'] != 'success' else None
        }
        
        # Add offset and confidence only if processing was successful
        if result['status'] == 'success' and result['valid_tracks']:
            simplified_result['offset'] = result['valid_tracks'][0]['offset']
            simplified_result['confidence'] = result['valid_tracks'][0]['confidence']
        else:
            simplified_result['offset'] = None
            simplified_result['confidence'] = None
            
        simplified_results.append(simplified_result)

    # save results
    output_file = os.path.join(opt.record_path, 'processing_results.csv')
    pd.DataFrame(simplified_results).to_csv(output_file, index=False)

if __name__ == '__main__':
    main()