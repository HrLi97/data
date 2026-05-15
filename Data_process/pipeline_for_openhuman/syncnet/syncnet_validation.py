import os
import glob
import pickle
import subprocess
import pandas as pd
import numpy as np
from shutil import rmtree
from scipy import signal
from scipy.io import wavfile
from scipy.interpolate import interp1d
from SyncNetInstance_a import *
from detectors import S3FD
from scenedetect.video_manager import VideoManager
from scenedetect.scene_manager import SceneManager
from scenedetect.stats_manager import StatsManager
from scenedetect.detectors import ContentDetector
from clearvoice import ClearVoice

def process_videos(opt):
    video_folder = opt.video_folder
    video_files = glob.glob(os.path.join(video_folder, '*.mp4')) + glob.glob(os.path.join(video_folder, '*.ts'))

    valid_videos = []
    remove_videos = []

    previous_reference = None

    for videofile in video_files:
        try:
            opt.reference = os.path.basename(videofile).split('.')[0]
            opt.videofile = videofile

            cleanup_directories(opt, previous_reference)
            previous_reference = opt.reference

            # Convert video and extract frames
            convert_video(opt)

            # audio segmentation and audio enhancement
            #process_audio(opt)

            # Face detection
            faces = inference_video(opt)
            #print(faces)
            if all(not face for face in faces):
                remove_videos.append({'videofile': videofile, 'noface': True, 'noscene': None, 'offset': None, 'confidence': None})
                os.remove(videofile)
                break

            # Scene detection
            scenes = scene_detect(opt)
            if all(not scene for scene in scenes):
                remove_videos.append({'videofile': videofile, 'noface': False, 'noscene': True, 'offset': None, 'confidence': None})
                os.remove(videofile)
                break

            # Face tracking
            alltracks = []
            for shot in scenes:
                if shot[1].frame_num - shot[0].frame_num >= opt.min_track:
                    alltracks.extend(track_shot(opt, faces[shot[0].frame_num:shot[1].frame_num]))

            # Face tracking crop
            vidtracks = []
            for ii, track in enumerate(alltracks):
                vidtracks.append(crop_video(opt, track, os.path.join(opt.crop_dir, opt.reference, '%05d' % ii)))

            savepath = os.path.join(opt.work_dir, opt.reference, 'tracks.pckl')
            with open(savepath, 'wb') as fil:
                pickle.dump(vidtracks, fil)

            # SyncNet processing
            s = SyncNetInstance()
            s.loadParameters(opt.initial_model)

            flist = glob.glob(os.path.join(opt.crop_dir, opt.reference, '0*.avi'))
            flist.sort()
            dists = []
            for idx, fname in enumerate(flist):
                try:
                    offset, conf, dist = s.evaluate(opt, videofile=fname)
                    if offset <= opt.max_offset and conf >= opt.min_confidence:
                        valid_videos.append({'videofile': videofile, 'noface': False, 'noscene': False, 'offset': offset, 'confidence': conf})
                    else:
                        remove_videos.append({'videofile': videofile, 'noface': False, 'noscene': False, 'offset': offset, 'confidence': conf})
                        os.remove(videofile)
                except Exception as e:
                    print(f"Error processing video, skipped {fname}: {e}")
                    #raise RuntimeError(f"Video processing error: {fname}. Error: {e}")

        except Exception as e:
            print(f"Error loading or processing video, skipped {videofile}: {e}")
            #raise RuntimeError(f"Video discarded: {videofile}. Error: {e}")
    
    remove_videos_df = pd.DataFrame(remove_videos)
    removed_videos_path = opt.removed_videos_path
    remove_videos_df.to_csv(removed_videos_path, index=False)
    return removed_videos_path

def convert_video(opt):
    command = ("ffmpeg -y -i %s -qscale:v 2 -async 1 -r 25 %s" % (opt.videofile, os.path.join(opt.avi_dir, opt.reference, 'video.avi')))
    subprocess.call(command, shell=True, stdout=None)

    command = ("ffmpeg -y -i %s -qscale:v 2 -threads 1 -f image2 %s" % (os.path.join(opt.avi_dir, opt.reference, 'video.avi'), os.path.join(opt.frames_dir, opt.reference, '%06d.jpg')))
    subprocess.call(command, shell=True, stdout=None)

    command = ("ffmpeg -y -i %s -ac 1 -vn -acodec pcm_s16le -ar 16000 %s" % (os.path.join(opt.avi_dir, opt.reference, 'video.avi'), os.path.join(opt.avi_dir, opt.reference, 'audio.wav')))
    subprocess.call(command, shell=True, stdout=None)

def cleanup_directories(opt, previous_reference=None):
    if previous_reference:
        for dir_name in [opt.work_dir, opt.crop_dir, opt.avi_dir, opt.frames_dir, opt.tmp_dir]:
            path = os.path.join(dir_name, previous_reference)
            if os.path.exists(path):
                rmtree(path)

    os.makedirs(os.path.join(opt.work_dir, opt.reference), exist_ok=True)
    os.makedirs(os.path.join(opt.crop_dir, opt.reference), exist_ok=True)
    os.makedirs(os.path.join(opt.avi_dir, opt.reference), exist_ok=True)
    os.makedirs(os.path.join(opt.frames_dir, opt.reference), exist_ok=True)
    os.makedirs(os.path.join(opt.tmp_dir, opt.reference), exist_ok=True)

# ==================== functions for syncnet ====================

# face detect
def inference_video(opt):
    DET = S3FD(device='cuda')
    flist = glob.glob(os.path.join(opt.frames_dir, opt.reference, '*.jpg'))
    flist.sort()
    dets = []
    for fidx, fname in enumerate(flist):
        start_time = time.time()
        image = cv2.imread(fname)
        image_np = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        bboxes = DET.detect_faces(image_np, conf_th=0.9, scales=[opt.facedet_scale])
        dets.append([])
        for bbox in bboxes:
            dets[-1].append({'frame': fidx, 'bbox': (bbox[:-1]).tolist(), 'conf': bbox[-1]})
        elapsed_time = time.time() - start_time
        print('%s-%05d; %d dets; %.2f Hz' % (os.path.join(opt.avi_dir, opt.reference, 'video.avi'), fidx, len(dets[-1]), (1 / elapsed_time)))

    savepath = os.path.join(opt.work_dir, opt.reference, 'faces.pckl')
    with open(savepath, 'wb') as fil:
        pickle.dump(dets, fil)
    return dets

# scene detect
def scene_detect(opt):
    video_manager = VideoManager([os.path.join(opt.avi_dir, opt.reference, 'video.avi')])
    stats_manager = StatsManager()
    scene_manager = SceneManager(stats_manager)
    scene_manager.add_detector(ContentDetector())
    base_timecode = video_manager.get_base_timecode()
    video_manager.set_downscale_factor()
    video_manager.start()
    scene_manager.detect_scenes(frame_source=video_manager)
    scene_list = scene_manager.get_scene_list(base_timecode)
    savepath = os.path.join(opt.work_dir, opt.reference, 'scene.pckl')

    if scene_list == []:
        scene_list = [(video_manager.get_base_timecode(), video_manager.get_current_timecode())]

    with open(savepath, 'wb') as fil:
        pickle.dump(scene_list, fil)

    print('%s - scenes detected %d' % (os.path.join(opt.avi_dir, opt.reference, 'video.avi'), len(scene_list)))
    return scene_list

def track_shot(opt, scenefaces):
    iouThres = 0.5
    tracks = []
    while True:
        track = []
        for framefaces in scenefaces:
            for face in framefaces:
                if not track:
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
        if not track:
            break
        elif len(track) > opt.min_track:
            framenum = np.array([f['frame'] for f in track])
            bboxes = np.array([np.array(f['bbox']) for f in track])
            frame_i = np.arange(framenum[0], framenum[-1] + 1)
            bboxes_i = []
            for ij in range(0, 4):
                interpfn = interp1d(framenum, bboxes[:, ij])
                bboxes_i.append(interpfn(frame_i))
            bboxes_i = np.stack(bboxes_i, axis=1)
            if max(np.mean(bboxes_i[:, 2] - bboxes_i[:, 0]), np.mean(bboxes_i[:, 3] - bboxes_i[:, 1])) > opt.min_face_size:
                tracks.append({'frame': frame_i, 'bbox': bboxes_i})
    return tracks

def crop_video(opt, track, cropfile):
    flist = glob.glob(os.path.join(opt.frames_dir, opt.reference, '*.jpg'))
    flist.sort()
    fourcc = cv2.VideoWriter_fourcc(*'XVID')
    vOut = cv2.VideoWriter(cropfile + 't.avi', fourcc, opt.frame_rate, (224, 224))
    dets = {'x': [], 'y': [], 's': []}
    for det in track['bbox']:
        dets['s'].append(max((det[3] - det[1]), (det[2] - det[0])) / 2)
        dets['y'].append((det[1] + det[3]) / 2)
        dets['x'].append((det[0] + det[2]) / 2)
    dets['s'] = signal.medfilt(dets['s'], kernel_size=13)
    dets['x'] = signal.medfilt(dets['x'], kernel_size=13)
    dets['y'] = signal.medfilt(dets['y'], kernel_size=13)

    for fidx, frame in enumerate(track['frame']):
        cs = opt.crop_scale
        bs = dets['s'][fidx]
        bsi = int(bs * (1 + 2 * cs))
        image = cv2.imread(flist[frame])
        frame = np.pad(image, ((bsi, bsi), (bsi, bsi), (0, 0)), 'constant', constant_values=(110, 110))
        my = dets['y'][fidx] + bsi
        mx = dets['x'][fidx] + bsi
        face = frame[int(my - bs):int(my + bs * (1 + 2 * cs)), int(mx - bs * (1 + cs)):int(mx + bs * (1 + cs))]
        vOut.write(cv2.resize(face, (224, 224)))

    audiotmp = os.path.join(opt.tmp_dir, opt.reference, 'audio.wav')
    audiostart = (track['frame'][0]) / opt.frame_rate
    audioend = (track['frame'][-1] + 1) / opt.frame_rate
    vOut.release()

    command = ("ffmpeg -y -i %s -ss %.3f -to %.3f %s" % (os.path.join(opt.avi_dir, opt.reference, 'audio.wav'), audiostart, audioend, audiotmp))
    subprocess.call(command, shell=True, stdout=None)

    command = ("ffmpeg -y -i %st.avi -i %s -c:v copy -c:a copy %s.avi" % (cropfile, audiotmp, cropfile))
    subprocess.call(command, shell=True, stdout=None)

    print('Written %s' % cropfile)
    os.remove(cropfile + 't.avi')
    # print('Mean pos: x %.2f y %.2f s %.2f' % (np.mean(dets['x']), np.mean(dets['y']), np.mean(dets['s'])))
    return {'track': track, 'proc_track': dets}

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