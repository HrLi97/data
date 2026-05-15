import os
import argparse
import time
from syncnet_validation import process_videos


# ==================== PARSE ARGS ====================

parser = argparse.ArgumentParser(description="Process videos for face tracking and synchronization.")
parser.add_argument('--video_folder', type=str, default='/home/ubuntu/MyFiles/ruidi/syncnet_python/processvideo', help='Path to the folder containing video files.')
parser.add_argument('--data_dir', type=str, default='/home/ubuntu/MyFiles/ruidi/syncnet_python/data/work', help='Base directory for output data.')
parser.add_argument('--facedet_scale',  type=float, default=0.2, help='Scale factor for face detection')
parser.add_argument('--crop_scale',     type=float, default=0.40, help='Scale bounding box')
parser.add_argument('--initial_model', type=str, default='/home/ubuntu/MyFiles/ruidi/syncnet_python/data/syncnet_v2.model', help='Path to the SyncNet model.')
parser.add_argument('--min_track', type=int, default=20, help='Minimum track length')
parser.add_argument('--batch_size', type=int, default=20, help='')
parser.add_argument('--vshift', type=int, default=10, help='')
parser.add_argument('--frame_rate', type=int, default=25, help='')
parser.add_argument('--num_failed_det', type=int, default=25,   help='Number of missed detections allowed before tracking is stopped')
parser.add_argument('--min_face_size',  type=int, default=100,  help='Minimum face size in pixels')
parser.add_argument('--max_offset',  type=int, default=5,  help='Max Video-Audio offset')
parser.add_argument('--min_confidence',  type=int, default=1,  help='Minimum confidence value')
parser.add_argument('--removed_videos_path',  type=str, default='/home/ubuntu/MyFiles/ruidi/syncnet_python/removed_videos.csv',  help='path of removed videos record')
opt = parser.parse_args()

opt.avi_dir = os.path.join(opt.data_dir, 'pyavi')
opt.tmp_dir = os.path.join(opt.data_dir, 'pytmp')
opt.work_dir = os.path.join(opt.data_dir, 'pywork')
opt.crop_dir = os.path.join(opt.data_dir, 'pycrop')
opt.frames_dir = os.path.join(opt.data_dir, 'pyframes')

# will delete the audio-video mismatching data and return the delete file record as a csv.
start = time.time()
removed_videos_csv = process_videos(opt)
end = time.time()
process_time = end - start
print(f'The process time of total videos takes:', '%.3f' % process_time, 's')