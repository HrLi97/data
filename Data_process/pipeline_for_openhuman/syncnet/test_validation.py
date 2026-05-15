import argparse
import os
import glob
import subprocess
import cv2
import numpy as np
from scenedetect import VideoManager, SceneManager, ContentDetector, StatsManager
from detectors import S3FD
from SyncNetInstance import *
import pandas as pd
import shutil

class VideoProcessor:
    def __init__(self, opt):
        """Initialize the VideoProcessor with options"""
        self.opt = opt
        self.DET = S3FD(device='cuda')
        self.syncnet = SyncNetInstance()
        self.syncnet.loadParameters(self.opt.initial_model)
        print("All models loaded successfully!")

    def _setup_directories(self, reference):
        """Create necessary directories for video processing"""
        dirs = {
            'work_dir': os.path.join(self.opt.data_dir, 'pywork', reference),
            'crop_dir': os.path.join(self.opt.data_dir, 'pycrop', reference),
            'avi_dir': os.path.join(self.opt.data_dir, 'pyavi', reference),
            'frames_dir': os.path.join(self.opt.data_dir, 'pyframes', reference),
            'tmp_dir': os.path.join(self.opt.data_dir, 'pytmp', reference)
        }
        for dir_path in dirs.values():
            os.makedirs(dir_path, exist_ok=True)
        return dirs

    def _extract_video_audio(self, videofile, directories):
        """Extract frames and audio from video"""
        avi_path = os.path.join(directories['avi_dir'], 'video.avi')
        frames_pattern = os.path.join(directories['frames_dir'], '%06d.jpg')
        audio_path = os.path.join(directories['avi_dir'], 'audio.wav')

        subprocess.call(f"ffmpeg -y -i {videofile} -qscale:v 2 -async 1 -r {self.opt.frame_rate} {avi_path}", shell=True)
        subprocess.call(f"ffmpeg -y -i {avi_path} -qscale:v 2 -threads 1 -f image2 {frames_pattern}", shell=True)
        subprocess.call(f"ffmpeg -y -i {avi_path} -ac 1 -vn -acodec pcm_s16le -ar 16000 {audio_path}", shell=True)

    def _detect_faces(self, frames_dir):
        """Detect faces in extracted frames"""
        flist = sorted(glob.glob(os.path.join(frames_dir, '*.jpg')))
        dets = []
        for fidx, fname in enumerate(flist):
            image = cv2.imread(fname)
            image_np = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            bboxes = self.DET.detect_faces(image_np, conf_th=0.9, scales=[self.opt.facedet_scale])
            dets.append([{'frame': fidx, 'bbox': (bbox[:-1]).tolist(), 'conf': bbox[-1]} for bbox in bboxes])
        return dets

    def _detect_scenes(self, video_path):
        """Detect scenes in the video"""
        video_manager = VideoManager([video_path])
        stats_manager = StatsManager()
        scene_manager = SceneManager(stats_manager)
        scene_manager.add_detector(ContentDetector())
        base_timecode = video_manager.get_base_timecode()
        video_manager.set_downscale_factor()
        video_manager.start()
        scene_manager.detect_scenes(frame_source=video_manager)
        scene_list = scene_manager.get_scene_list(base_timecode)
        #savepath = os.path.join(opt.work_dir, opt.reference, 'scene.pckl')

        if scene_list == []:
            scene_list = [(video_manager.get_base_timecode(), video_manager.get_current_timecode())]

        # with open(savepath, 'wb') as fil:
        #     pickle.dump(scene_list, fil)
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
    
    def process_video(self, videofile):
        """Process a single video file and return validation results"""
        try:
            reference = os.path.basename(videofile).split('.')[0]
            directories = self._setup_directories(reference)

            # Extract frames and audio
            self._extract_video_audio(videofile, directories)

            # Detect faces
            dets = self._detect_faces(directories['frames_dir'])
            if not any(dets):
                return False

            # Detect scenes
            scenes = self._detect_scenes(os.path.join(directories['avi_dir'], 'video.avi'))
            if not scenes:
                return False

            # Face tracking
            alltracks = []
            for shot in scenes:
                if shot[1].frame_num - shot[0].frame_num >= opt.min_track:
                    alltracks.extend(self.track_shot(opt, dets[shot[0].frame_num:shot[1].frame_num]))

            # Face tracking crop
            vidtracks = []
            for ii, track in enumerate(alltracks):
                vidtracks.append(self.crop_video(opt, track, os.path.join(opt.crop_dir, opt.reference, '%05d' % ii)))

            # savepath = os.path.join(opt.work_dir, opt.reference, 'tracks.pckl')
            # with open(savepath, 'wb') as fil:
            #     pickle.dump(vidtracks, fil)

            flist = glob.glob(os.path.join(opt.crop_dir, opt.reference, '0*.avi'))
            flist.sort()
            dists = []
            for idx, fname in enumerate(flist):
                try:
                    offset, conf, dist = self.syncnet.evaluate(opt, videofile=fname)
                    if offset <= opt.max_offset and conf >= opt.min_confidence:
                        return True
                except Exception as e:
                    print(f"Error processing video, skipped {fname}: {e}")
                    #raise RuntimeError(f"Video processing error: {fname}. Error: {e}")

            return False

        except Exception as e:
            print(f"Error processing {videofile}: {str(e)}")
            return False

        # finally:
        #     # Cleanup
        #     for dir_path in directories.values():
        #         if os.path.exists(dir_path):
        #             shutil.rmtree(dir_path)

    def process_folder(self, save_results=True):
        """Process all videos in the specified folder"""
        video_files = glob.glob(os.path.join(self.opt.video_folder, '*.mp4'))
        results = []

        for videofile in video_files:
            video_name = os.path.basename(videofile)
            is_valid = self.process_video(videofile)
            results.append({
                'video_name': video_name,
                'is_valid': is_valid
            })
            print(f"Processed {video_name}: {'Valid' if is_valid else 'Invalid'}")

        if save_results:
            output_file = os.path.join(self.opt.data_dir, 'validation_results.csv')
            pd.DataFrame(results).to_csv(output_file, index=False)
            print(f"\nResults saved to {output_file}")

        return results

def main():
    # Parse arguments
    parser = argparse.ArgumentParser()
    parser.add_argument('--video_folder', type=str, default='/home/ubuntu/MyFiles/ruidi/syncnet_python/processvideo')
    parser.add_argument('--data_dir', type=str, default='/home/ubuntu/MyFiles/ruidi/syncnet_python/data/work')
    parser.add_argument('--initial_model', type=str, default='/home/ubuntu/MyFiles/ruidi/syncnet_python/data/syncnet_v2.model')
    parser.add_argument('--facedet_scale', type=float, default=0.1)
    parser.add_argument('--min_confidence', type=float, default=1.5)
    parser.add_argument('--max_offset', type=int, default=5)
    parser.add_argument('--min_offset',  type=int, default=-5,  help='Min Video-Audio offset')
    parser.add_argument('--frame_rate', type=int, default=25)
    parser.add_argument('--vshift', type=int, default=10, help='')
    parser.add_argument('--min_track', type=int, default=100)
    parser.add_argument('--batch_size', type=int, default=1, help='')
    parser.add_argument('--num_failed_det', type=int, default=25)
    parser.add_argument('--crop_scale', type=float, default=0.40)
    parser.add_argument('--min_face_size',  type=int, default=100,  help='Minimum face size in pixels')
    opt = parser.parse_args()

    # Initialize and run processor
    processor = VideoProcessor(opt)
    processor.process_folder()

if __name__ == "__main__":
    main()