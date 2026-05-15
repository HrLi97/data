import subprocess
import jsonlines
import numpy as np
import json
import os
def visualize_keypoints_video(jsonl_path, output_path, width=604, height=1080):
    """
    Visualize keypoints from JSONL file using FFmpeg for video saving
    """
    # FFmpeg command setup
    command = [
        'ffmpeg',
        '-y',  # Overwrite output file if it exists
        '-f', 'rawvideo',
        '-vcodec', 'rawvideo',
        '-s', f'{width}x{height}',
        '-pix_fmt', 'rgb24',
        '-r', '30',  # Frame rate
        '-i', '-',  # Read from pipe
        '-c:v', 'libx264',
        '-preset', 'fast',
        '-crf', '23',  # Quality (0-51, lower is better)
        '-pix_fmt', 'yuv420p',  # Required for compatibility
        output_path
    ]

    # Start FFmpeg process
    process = subprocess.Popen(command, stdin=subprocess.PIPE)

    def draw_circle(frame, point, radius, color):
        x, y = point
        y = min(max(y, 0), height-1)
        x = min(max(x, 0), width-1)
        for cy in range(max(0, y-radius), min(height, y+radius+1)):
            for cx in range(max(0, x-radius), min(width, x+radius+1)):
                if (cx-x)**2 + (cy-y)**2 <= radius**2:
                    frame[cy, cx] = color

    def draw_line(frame, pt1, pt2, color, thickness=2):
        x1, y1 = pt1
        x2, y2 = pt2
        dx = x2 - x1
        dy = y2 - y1
        steps = max(abs(dx), abs(dy))
        if steps == 0:
            return
        x_inc = dx / steps
        y_inc = dy / steps
        x, y = x1, y1
        for _ in range(int(steps)):
            for t in range(-thickness//2, thickness//2+1):
                cy = int(y + t)
                cx = int(x + t)
                if 0 <= cy < height and 0 <= cx < width:
                    frame[cy, cx] = color
            x += x_inc
            y += y_inc

    try:
        # Read JSONL file
        with jsonlines.open(jsonl_path) as reader:
            for frame_data in reader:
                # Parse JSON string if needed
                if isinstance(frame_data, str):
                    frame_data = json.loads(frame_data)
                
                # Create blank frame (RGB format)
                frame = np.zeros((height, width, 3), dtype=np.uint8)
                
                # Draw body keypoints
                if 'bodies' in frame_data:
                    body_points = np.array(frame_data['bodies']['candidate'])
                    body_points = body_points * np.array([width, height])
                    body_points = body_points.astype(np.int32)
                    
                    # Draw body keypoints
                    for point in body_points:
                        draw_circle(frame, tuple(point), 3, (0, 255, 0))
                    
                    # Draw connections between points
                    if len(body_points) > 0:
                        connections = [
                            (0, 1), (1, 2), (1, 5), (2, 3), (3, 4),
                            (5, 6), (6, 7), (1, 8), (8, 9), (9, 10),
                            (1, 11), (11, 12), (12, 13), (0, 14),
                            (14, 16), (0, 15), (15, 17)
                        ]
                        
                        for connection in connections:
                            pt1 = tuple(body_points[connection[0]])
                            pt2 = tuple(body_points[connection[1]])
                            draw_line(frame, pt1, pt2, (0, 255, 255))
                
                # Draw face landmarks
                if 'faces' in frame_data and len(frame_data['faces']['candidate']) > 0:
                    face_points = np.array(frame_data['faces']['candidate'][0])
                    face_points = face_points * np.array([width, height])
                    face_points = face_points.astype(np.int32)
                    
                    for point in face_points:
                        draw_circle(frame, tuple(point), 1, (255, 0, 0))
                
                # Draw hand landmarks
                if 'hands' in frame_data:
                    hand_points = np.array(frame_data['hands']['candidate'])
                    for hand in hand_points:
                        hand_coords = np.array(hand)
                        valid_points = hand_coords != -1.0
                        valid_coords = hand_coords[valid_points].reshape(-1, 2)
                        if len(valid_coords) > 0:
                            valid_coords = (valid_coords * np.array([width, height])).astype(np.int32)
                            for point in valid_coords:
                                draw_circle(frame, tuple(point), 2, (0, 0, 255))
                
                # Write frame to FFmpeg process
                process.stdin.write(frame.tobytes())

    except Exception as e:
        print(f"Error processing video: {e}")
        raise e
    finally:
        # Properly close FFmpeg process
        if process.stdin:
            process.stdin.close()
        process.wait()


jsonl_path = "/home/ubuntu/MyFiles/ruidi/sapiens/dance_0528/IMG_7300-2_sapiens.jsonl"
output_path = "/home/ubuntu/MyFiles/ruidi/sapiens/dance_0528/IMG_7300-2_visualization.mp4"
visualize_keypoints_video(jsonl_path, output_path)