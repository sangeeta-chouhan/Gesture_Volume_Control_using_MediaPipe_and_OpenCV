# Gesture volume control 

# 1. import libraries 
import cv2
import math
import numpy as np 
import os 
import mediapipe as mp 
import csv
from ctypes import cast, POINTER
from comtypes import CLSCTX_ALL
from pycaw.pycaw import AudioUtilities, IAudioEndpointVolume


print(np.__version__)

# 1. Initialize Windows Audio via pycaw
devices = AudioUtilities.GetSpeakers()
interface = devices.Activate(IAudioEndpointVolume._iid_, CLSCTX_ALL, None)
volume = cast(interface, POINTER(IAudioEndpointVolume))

# 2. Initialize MediaPipe Hands 

tracker = mp.solutions.hands.Hands(max_num_hands=2, min_detection_confidence=0.6)
mp_drawing = mp.solutions.drawing_utils
print(mp_drawing)
mp_hands = mp.solutions.hands
print(mp_hands )

cap = cv2.VideoCapture(0) 

# Initial bar height (400 = bottom/0%, 150 = top/100%)
bar_y = 400
vol_percent = 0


# open a CSV file to save coordinates 

with open("data.csv",mode="w",newline="") as f:
    writer = csv.writer(f)
    # 1. Write a single header row
    writer.writerow(["frame","thumb_x","thumb_y","index_x","index_y"])
    points_list = [] 
    
    frame_num = 1
    while cap.isOpened():
        ret, frame = cap.read()  # image in BGR now 
        if not ret: 
            break
        h,w,_ = frame.shape  # Get image height and width in pixels
        #print(h,w)
        # • tracker.process(...): Runs the palm detector and landmark model on that RGB image and stores everything it found inside the out object.

        out = tracker.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)) # Run detection on an RGB frame
        if out.multi_hand_landmarks:  # Holds a list of detected hands (for example, [hand_1, hand_2]).
            for pts in out.multi_hand_landmarks:
               
                points_list.append(pts)
                
                # Get Thumb Tip (4) and Index Fingertip (8)
    
                thumb = pts.landmark[mp_hands.HandLandmark.THUMB_TIP]
                index = pts.landmark[mp_hands.HandLandmark.INDEX_FINGER_TIP]
                
                # 2. Convert normalized (0.0 - 1.0) coordinates to pixels
                x1,y1 = int(thumb.x * w) , int(thumb.y * h)
                x2,y2 = int(index.x * w) , int(index.y * h)
                
                # 3. Save to CSV and draw a dot to verify
                writer.writerow([frame_num, x1, y1, x2, y2])
                
                # Draw circles on fingertips and a line between them
                cv2.circle(frame, (x1, y1), 10, (0, 255, 0), -1)
                cv2.circle(frame, (x2, y2), 10, (0, 255, 0), -1)
                cv2.line(frame,(x1,y1),(x2,y2),(255,0,255),3)
                
                # Calculate pixel distance between fingers
                distance = math.hypot(x2-x1,y2-y1) #  Computes the straight-line distance in pixels between (x1, y1) and (x2, y2).
                
                # Map distance (30px to 200px) -> Scalar Volume (0.0 to 1.0)
                #  Translates your finger pinch range (30 pixels when pinched together up to 200 pixels when spread apart)
                # smoothly into 0 to 100. we can tweak [30, 200] depending on how close you sit to your webcam.
                vol_scalar = np.interp(distance,[30,200],[0.0,1.0]) 
                volume.SetMasterVolumeLevelScalar(vol_scalar, None)
                # [30,200] :  The expected input range in pixels (minimum to maximum pinch distance).
                #  [400,150] : the target output Y-coordinates on your OpenCV frame.

                bar_y = int(np.interp(distance,[30,200],[400,150]))
                
                
                vol_percent = int(vol_scalar * 100)
                # 3. Draw the Visual Volume Bar (always visible on screen)
                cv2.rectangle(frame,(50,150),(85,400),(255,0,0),3)
                cv2.rectangle(frame,(50,bar_y),(85,400),(255,0,0),cv2.FILLED)
                
                # Percentage label below the bar
                cv2.putText(frame,f"Vol : {int(vol_percent)} %" , (30,50),
                            cv2.FONT_HERSHEY_SIMPLEX,1,(0,255,0),3)
                
                #  A built-in list of index pairs (like (0, 1), (5, 6), (7, 8)) that tells MediaPipe which dots to connect with lines to form the fingers and palm.
                mp.solutions.drawing_utils.draw_landmarks(frame, pts, mp.solutions.hands.HAND_CONNECTIONS)
        else:
            None
        cv2.imshow("Gesture Volume Control", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

print(len(points_list))
cap.release()
cv2.destroyAllWindows()
































