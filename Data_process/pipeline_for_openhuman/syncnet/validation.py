import argparse
import os
import glob
import subprocess
import time
import cv2
import numpy as np
import pickle
import signal
from scipy.io import wavfile
from scenedetect import VideoManager, SceneManager, ContentDetector
from detectors import S3FD
from SyncNetInstance import *
import pandas as pd
import shutil

def parse_arguments():
    parser = argparse.ArgumentParser(description="Process videos for face tracking and synchronization.")
    parser.add_argument('--video_folder', type=str, default='/home/ubuntu/MyFiles/ruidi/syncnet_python/processvideo', help='Path to the folder containing video files.')
    parser.add_argument('--data_dir', type=str, default='/home/ubuntu/MyFiles/ruidi/syncnet_python/data/work', help='Base directory for output data.')
    parser.add_argument('--facedet_scale',  type=float, default=0.1, help='Scale factor for face detection')
    parser.add_argument('--initial_model', type=str, default='/home/ubuntu/MyFiles/ruidi/syncnet_python/data/syncnet_v2.model', help='Path to the SyncNet model.')
    
    # Added parameters for more control
    parser.add_argument('--min_confidence', type=float, default=3.0, help='Minimum confidence threshold')
    parser.add_argument('--max_offset', type=int, default=2, help='Maximum acceptable offset')
    parser.add_argument('--frame_rate', type=int, default=25, help='Frame rate for video processing')
    parser.add_argument('--min_track', type=int, default=100, help='Minimum track length')
    parser.add_argument('--num_failed_det', type=int, default=25, help='Number of failed detections allowed')
    parser.add_argument('--crop_scale', type=float, default=0.40, help='Crop scale for face tracking')
    
    return parser.parse_args()

def setup_directories(base_dir, reference):
    """Create necessary directories for video processing"""
    dirs = ['work', 'crop', 'avi', 'frames', 'tmp']
    for dir_name in dirs:
        full_path = os.path.join(base_dir, f'py{dir_name}', reference)
        os.makedirs(full_path, exist_ok=True)
    return {
        'work_dir': os.path.join(base_dir, 'pywork', reference),
        'crop_dir': os.path.join(base_dir, 'pycrop', reference),
        'avi_dir': os.path.join(base_dir, 'pyavi', reference),
        'frames_dir': os.path.join(base_dir, 'pyframes', reference),
        'tmp_dir': os.path.join(base_dir, 'pytmp', reference)
    }

def process_single_video(videofile, opt, directories):
    """
    Process a single video file through the entire pipeline
    
    Args:
        videofile (str): Path to the video file
        opt (argparse.Namespace): Configuration options
        directories (dict): Directories for different processing stages
    
    Returns:
        dict: Dictionary with validation results
    """
    try:
        # Set reference name from video filename
        opt.reference = os.path.basename(videofile).split('.')[0]
        opt.videofile = videofile

        # Update opt with directory paths
        for key, path in directories.items():
            setattr(opt, key, path)

        # Convert video and extract frames/audio
        subprocess.call(f"ffmpeg -y -i {opt.videofile} -qscale:v 2 -async 1 -r {opt.frame_rate} {opt.avi_dir}/video.avi", shell=True)
        subprocess.call(f"ffmpeg -y -i {opt.avi_dir}/video.avi -qscale:v 2 -threads 1 -f image2 {opt.frames_dir}/%06d.jpg", shell=True)
        subprocess.call(f"ffmpeg -y -i {opt.avi_dir}/video.avi -ac 1 -vn -acodec pcm_s16le -ar 16000 {opt.avi_dir}/audio.wav", shell=True)

        # Face detection
        DET = S3FD(device='cuda')
        #flist = sorted(glob.glob(os.path.join(opt.frames_dir, '*.jpg')))
        flist = glob.glob(os.path.join(opt.frames_dir, opt.reference, '*.jpg'))
        dets = []
        for fidx, fname in enumerate(flist):
            image = cv2.imread(fname)
            image_np = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            bboxes = DET.detect_faces(image_np, conf_th=0.9, scales=[opt.facedet_scale])
            dets.append([{'frame': fidx, 'bbox': (bbox[:-1]).tolist(), 'conf': bbox[-1]} for bbox in bboxes])

        # Scene detection
        video_manager = VideoManager([os.path.join(opt.avi_dir,opt.reference,'video.avi')])
        scene_manager = SceneManager()
        scene_manager.add_detector(ContentDetector())
        video_manager.set_downscale_factor()
        video_manager.start()
        scene_manager.detect_scenes(frame_source=video_manager)
        scene_list = scene_manager.get_scene_list()
        video_manager.release()

        # Face tracking (simplified version of your original function)
        def track_faces(scene_start, scene_end):
            tracks = []
            scene_dets = dets[scene_start.frame_num:scene_end.frame_num]
            # Implement your face tracking logic here
            # This is a placeholder and should be replaced with your actual tracking algorithm
            return tracks

        # SyncNet processing
        s = SyncNetInstance()
        s.loadParameters(opt.initial_model)


        # Prepare results storage
        valid_videos = []
        remove_videos = []

        # Process each scene
        for shot in scene_list:
            if shot[1].frame_num - shot[0].frame_num >= opt.min_track:
                tracks = track_faces(shot[0], shot[1])
                
                # Crop and evaluate tracks
                for ii, track in enumerate(tracks):
                    # Crop video for this track
                    cropfile = os.path.join(opt.crop_dir, opt.reference, f'{ii:05d}.avi')
                    # Your existing crop_video logic here
                    
                    # SyncNet evaluation
                    offset, conf, dist = s.evaluate(opt, videofile=cropfile)
                    print("Audio Video offset: ", offset)
                    print("Confidence: ", conf)
                    
                    # Filtering logic
                    if offset <= opt.max_offset and conf >= opt.min_confidence:
                        valid_videos.append({
                            'videofile': videofile, 
                            'offset': offset, 
                            'confidence': conf
                        })
                    else:
                        remove_videos.append({
                            'videofile': videofile, 
                            'offset': offset, 
                            'confidence': conf
                        })
                        # Remove invalid crop
                        if os.path.exists(cropfile):
                            os.remove(cropfile)

        return {
            'valid_videos': valid_videos,
            'remove_videos': remove_videos
        }

    except Exception as e:
        print(f"Error processing {videofile}: {str(e)}")
        return {
            'valid_videos': [],
            'remove_videos': [{'videofile': videofile, 'error': str(e)}]
        }
    finally:
        # Clean up temporary files and directories
        for dir_path in directories.values():
            if os.path.exists(dir_path):
                shutil.rmtree(dir_path)

def main():
    # Parse arguments
    opt = parse_arguments()

    # Prepare output CSV paths
    valid_videos_path = os.path.join(opt.data_dir, 'valid_videos.csv')
    remove_videos_path = os.path.join(opt.data_dir, 'removed_videos.csv')

    # Initialize result storage
    all_valid_videos = []
    all_removed_videos = []

    # Get list of video files
    video_files = glob.glob(os.path.join(opt.video_folder, '*.mp4'))

    # Process each video
    for videofile in video_files:
        # Setup directories for this video
        directories = setup_directories(opt.data_dir, 
                                        os.path.basename(videofile).split('.')[0])
        
        # Process the video
        results = process_single_video(videofile, opt, directories)
        
        # Accumulate results
        all_valid_videos.extend(results['valid_videos'])
        all_removed_videos.extend(results['remove_videos'])

    # Save results to CSV
    pd.DataFrame(all_valid_videos).to_csv(valid_videos_path, index=False)
    pd.DataFrame(all_removed_videos).to_csv(remove_videos_path, index=False)

    print(f"Processed {len(video_files)} videos")
    print(f"Saved {len(all_valid_videos)} valid videos to {valid_videos_path}")
    print(f"Saved {len(all_removed_videos)} removed videos to {remove_videos_path}")

if __name__ == "__main__":
    main()