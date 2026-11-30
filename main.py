"""AI Touchless Drawing Board: draw in the air with your index finger using a webcam."""

import sys

import cv2

from canvas_module import PaintCanvas
from hand_tracking_module import HandDetector

WINDOW_NAME = "AI Touchless Drawing Board"
CAMERA_INDEX = 0
REQUESTED_WIDTH, REQUESTED_HEIGHT = 1280, 720

# MediaPipe hand landmark indices
INDEX_TIP, INDEX_PIP = 8, 6
MIDDLE_TIP, MIDDLE_PIP = 12, 10


def open_camera(index=CAMERA_INDEX):
    """Open the webcam; on Windows fall back to DirectShow if the default backend fails."""
    cap = cv2.VideoCapture(index)
    if not cap.isOpened() and sys.platform.startswith("win"):
        cap = cv2.VideoCapture(index, cv2.CAP_DSHOW)
    if not cap.isOpened():
        return None
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, REQUESTED_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, REQUESTED_HEIGHT)
    return cap


def main():
    cap = open_camera()
    if cap is None:
        print(f"Error: could not open webcam {CAMERA_INDEX}. "
              "Check that no other app is using it and that camera access is allowed.")
        return 1

    success, frame = cap.read()
    if not success:
        print("Error: the webcam opened but returned no image.")
        cap.release()
        return 1

    # Size the canvas from the real frame: many webcams ignore the 1280x720 request
    height, width = frame.shape[:2]
    print(f"Camera resolution: {width}x{height}")
    paint_board = PaintCanvas(width=width, height=height)

    print("AI Drawing Board started. Index finger = draw, index + middle = hover, "
          "'c' = clear, 'q' or Esc = quit.")

    with HandDetector(detection_con=0.85) as detector:
        try:
            while True:
                success, img = cap.read()
                if not success:
                    print("Webcam stream ended.")
                    break

                img = cv2.flip(img, 1)  # mirror view feels natural for drawing
                img = detector.find_hands(img)
                lm_list = detector.find_position(img)

                if lm_list:
                    x1, y1 = lm_list[INDEX_TIP][1], lm_list[INDEX_TIP][2]
                    # A finger counts as "up" when its tip is above its middle joint (PIP)
                    index_up = lm_list[INDEX_TIP][2] < lm_list[INDEX_PIP][2]
                    middle_up = lm_list[MIDDLE_TIP][2] < lm_list[MIDDLE_PIP][2]

                    if index_up and not middle_up:          # drawing mode
                        cv2.circle(img, (x1, y1), 10, paint_board.brush_color, cv2.FILLED)
                        paint_board.draw(img, x1, y1)
                    elif index_up and middle_up:            # hover mode: move without drawing
                        paint_board.reset_tracking()
                        cv2.circle(img, (x1, y1), 10, (0, 255, 255), cv2.FILLED)
                    else:                                   # any other hand pose: pen up
                        paint_board.reset_tracking()
                else:
                    paint_board.reset_tracking()

                cv2.imshow(WINDOW_NAME, paint_board.merge_with_feed(img))

                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):  # 'q' or Esc
                    break
                if key == ord("c"):
                    paint_board.clear()
                # Stop when the window is closed with the X button
                if cv2.getWindowProperty(WINDOW_NAME, cv2.WND_PROP_VISIBLE) < 1:
                    break
        finally:
            cap.release()
            cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    sys.exit(main())
