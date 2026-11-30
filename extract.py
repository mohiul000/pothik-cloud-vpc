import cv2
import os
import numpy as np

base_dir = "raw_dataset"
output_folder = "extracted_frames_clean"

if not os.path.exists(output_folder):
    os.makedirs(output_folder)

video_subfolders = ["ccvt_clips", "source_videos_phone"]
total_saved = 0

# থ্রেশহোল্ড যত বেশি দেবেন, ফিল্টার তত কড়া হবে। 
# যদি মনে হয় এখনও বেশি ছবি আসছে, তবে এটি বাড়িয়ে ২৫.০ বা ৩০.০ করে দিতে পারেন।
DIFFERENCE_THRESHOLD = 20.0 

def calculate_difference(img1, img2):
    # দুটি ছবির পিক্সেলগুলোর গড় পার্থক্য বের করার ফাংশন
    gray1 = cv2.cvtColor(img1, cv2.COLOR_BGR2GRAY)
    gray2 = cv2.cvtColor(img2, cv2.COLOR_BGR2GRAY)
    diff = np.mean(np.abs(gray1.astype("float") - gray2.astype("float")))
    return diff

for subfolder in video_subfolders:
    subfolder_path = os.path.join(base_dir, subfolder)
    
    if not os.path.exists(subfolder_path):
        print(f"Directory not found: {subfolder_path}")
        continue
        
    video_files = [f for f in os.listdir(subfolder_path) if f.endswith(('.mp4', '.avi', '.mov', '.mkv'))]
    print(f"\nScanning folder '{subfolder}' found {len(video_files)} videos.")

    for video_name in video_files:
        video_path = os.path.join(subfolder_path, video_name)
        cap = cv2.VideoCapture(video_path)
        
        fps = cap.get(cv2.CAP_PROP_FPS)
        if fps <= 0:
            cap.release()
            continue
            
        # প্রতি ২ সেকেন্ড পর পর ফ্রেম ধরবে
        frame_interval = int(fps * 2) 
        frame_count = 0
        saved_count = 0
        base_name = os.path.splitext(video_name)[0]
        
        last_saved_frame = None

        while True:
            ret, frame = cap.read()
            if not ret:
                break
                
            # নির্দিষ্ট ইন্টারভ্যাল অনুযায়ী ফ্রেম চেক করা
            if frame_count % frame_interval == 0:
                # যদি এটি প্রথম ফ্রেম হয় অথবা আগের সেভ করা ফ্রেমের সাথে যথেষ্ট পার্থক্য থাকে
                if last_saved_frame is None or calculate_difference(frame, last_saved_frame) > DIFFERENCE_THRESHOLD:
                    
                    image_filename = f"{subfolder}_{base_name}_uniq_{saved_count:04d}.jpg"
                    image_path = os.path.join(output_folder, image_filename)
                    cv2.imwrite(image_path, frame)
                    
                    last_saved_frame = frame.copy()
                    saved_count += 1
                    total_saved += 1
                
            frame_count += 1

        cap.release()
        print(f" -> Extracted {saved_count} unique frames from {video_name}")

print(f"\nDone! Total {total_saved} clean unique frames saved in '{output_folder}'.")