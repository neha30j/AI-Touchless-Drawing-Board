import cv2
import mediapipe as mp
import os
import urllib.request

class HandDetector:
    def __init__(self, max_hands=1, detection_con=0.7, track_con=0.5):
        self.model_path = "hand_landmarker.task"
        
        # AUTOMATIC DOWNLOADER: If the Google AI model file is missing, download it seamlessly
        if not os.path.exists(self.model_path):
            print("Downloading Google MediaPipe AI Model (~9MB)... Please wait.")
            url = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task"
            urllib.request.urlretrieve(url, self.model_path)
            print("Download complete!")

        # Initialize the Modern MediaPipe Tasks API
        from mediapipe.tasks import python
        from mediapipe.tasks.python import vision

        base_options = python.BaseOptions(model_asset_path=self.model_path)
        options = vision.HandLandmarkerOptions(
            base_options=base_options,
            num_hands=max_hands,
            min_hand_detection_confidence=detection_con,
            min_hand_presence_confidence=track_con,
            running_mode=vision.RunningMode.VIDEO # Optimized for live webcam streams
        )
        self.detector = vision.HandLandmarker.create_from_options(options)
        self.results = None
        self.frame_timestamp = 0 # MediaPipe Video mode requires an increasing timestamp tracking counter

    def find_hands(self, img, draw=True):
        # Convert the frame to RGB (MediaPipe requirement)
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=img_rgb)
        
        # Advance our tracking frame timestamp
        self.frame_timestamp += 1
        
        # Run the AI hand detection
        self.results = self.detector.detect_for_video(mp_image, self.frame_timestamp)

        # Draw dots on joints if hands are found
        if draw and self.results and self.results.hand_landmarks:
            h, w, c = img.shape
            for hand_landmarks in self.results.hand_landmarks:
                for lm in hand_landmarks:
                    cx, cy = int(lm.x * w), int(lm.y * h)
                    cv2.circle(img, (cx, cy), 5, (0, 255, 0), cv2.FILLED) # Green tracking dots
                    
        return img

    def find_position(self, img, hand_no=0):
        lm_list = []
        
        # Re-format the modern coordinates to match our project structure
        if self.results and self.results.hand_landmarks:
            if hand_no < len(self.results.hand_landmarks):
                my_hand = self.results.hand_landmarks[hand_no]
                h, w, c = img.shape
                for idx, lm in enumerate(my_hand):
                    cx, cy = int(lm.x * w), int(lm.y * h)
                    lm_list.append([idx, cx, cy]) # Returns identical format [ID, X, Y] for main.py
                    
        return lm_list