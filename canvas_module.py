"""Persistent drawing layer that is blended on top of the live webcam image."""

import cv2
import numpy as np


class PaintCanvas:
    def __init__(self, width=1280, height=720, brush_color=(255, 0, 0), brush_thickness=15):
        self.width = width
        self.height = height
        self.brush_color = brush_color          # BGR, default blue
        self.brush_thickness = brush_thickness
        # Black canvas: every non-black pixel is treated as ink
        self.canvas = np.zeros((self.height, self.width, 3), np.uint8)
        # Previous fingertip position; None means "start a new stroke"
        self.xp, self.yp = None, None

    def draw(self, img, x, y):
        """Continue the current stroke to (x, y) on both the live frame and the canvas."""
        if self.xp is None:
            self.xp, self.yp = x, y
        cv2.line(img, (self.xp, self.yp), (x, y), self.brush_color, self.brush_thickness)
        cv2.line(self.canvas, (self.xp, self.yp), (x, y), self.brush_color, self.brush_thickness)
        self.xp, self.yp = x, y

    def reset_tracking(self):
        """End the current stroke so the next point does not connect to the old one."""
        self.xp, self.yp = None, None

    def clear(self):
        """Erase everything that has been drawn."""
        self.canvas[:] = 0
        self.reset_tracking()

    def merge_with_feed(self, img):
        """Overlay the drawing onto the camera frame (ink pixels replace camera pixels)."""
        if img.shape[:2] != self.canvas.shape[:2]:
            # Keep working if the camera resolution differs from the canvas size
            self.canvas = cv2.resize(self.canvas, (img.shape[1], img.shape[0]),
                                     interpolation=cv2.INTER_NEAREST)
            self.height, self.width = img.shape[:2]
        ink = np.any(self.canvas != 0, axis=2)  # works for any brush colour, including dark ones
        out = img.copy()
        out[ink] = self.canvas[ink]
        return out
