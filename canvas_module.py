import numpy as np
import cv2

class PaintCanvas:
    def __init__(self, width=1280, height=720):
        self.width = width
        self.height = height
        
        #Create a blank black canvas using NumPy (zeros mean black pixels)
        # 3 channels stand for Blue, Green, Red (BGR color space)
        self.canvas = np.zeros((self.height, self.width, 3), np.uint8)
        
        # Set up default drawing settings
        self.brush_color = (255, 0, 0) # Default color: Blue (represented as BGR)
        self.brush_thickness = 15
        
        # xp and yp track the "Previous X" and "Previous Y" coordinates of your finger
        # We start them at 0, 0
        self.xp, self.yp = 0, 0

    # This method updates our line drawing based on the finger's current positions (x, y)
    def draw(self, img, x, y):
        # If this is the very first frame or we just lifted our finger, 
        # set previous points to current points so we don't draw a line from (0,0)
        if self.xp == 0 and self.yp == 0:
            self.xp, self.yp = x, y

        # Draw a line from the previous point (xp, yp) to the current point (x, y)
        # We draw it on both the live camera feed (img) and our persistent canvas
        cv2.line(img, (self.xp, self.yp), (x, y), self.brush_color, self.brush_thickness)
        cv2.line(self.canvas, (self.xp, self.yp), (x, y), self.brush_color, self.brush_thickness)

        # CRITICAL: Update previous points to be the current points for the next loop frame
        self.xp, self.yp = x, y

    # This method resets tracking when you lift your hand or stop drawing
    def reset_tracking(self):
        self.xp, self.yp = 0, 0

    # This method merges our drawing canvas with the live webcam video feed
    def merge_with_feed(self, img):
        # Convert our canvas to grayscale (black and white)
        img_gray = cv2.cvtColor(self.canvas, cv2.COLOR_BGR2GRAY)
        
        # Create an inverse mask (flips black to white, and white lines to black)
        _, img_inv = cv2.threshold(img_gray, 50, 255, cv2.THRESH_BINARY_INV)
        img_inv = cv2.cvtColor(img_inv, cv2.COLOR_GRAY2BGR)
        
        # Combine the live camera frame and canvas using bitwise operations
        img = cv2.bitwise_and(img, img_inv)
        img = cv2.bitwise_or(img, self.canvas)
        return img