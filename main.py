import cv2
# Import the custom OOP classes we just built!
from hand_tracking_module import HandDetector
from canvas_module import PaintCanvas

def main():
    print("Program started")
    # 1. Initialize our Webcam (0 is usually the default built-in camera)
    cap = cv2.VideoCapture(0)
    print("Webcam initialized")
    cap.set(3, 1280) # Set frame width to 1280 pixels
    cap.set(4, 720)  # Set frame height to 720 pixels

    # 2. Instantiate our OOP Objects (creating actual objects from blueprints)
    detector = HandDetector(detection_con=0.85) # High confidence so it doesn't glitch
    print("MAIN: HandDetector object created")
    paint_board = PaintCanvas(width=1280, height=720)

    print("AI Drawing Board is starting... Press 'q' on your keyboard to quit!")

    # 3. The Main Game/Application Loop starts
    while True:
        # Read a frame from the webcam
        success, img = cap.read()
        if not success:
            break

        # Flip the image horizontally so it acts like a mirror (natural for drawing)
        img = cv2.flip(img, 1)

        # Send the frame to our HandDetector object to look for hands
        img = detector.find_hands(img)
        
        # Get the list of coordinates for all 21 points on the hand
        lm_list = detector.find_position(img)

        if len(lm_list) != 0:
            # Point #8 is the tip of your index finger
            # lm_list[8] gives us [id, x, y]. We just want the X and Y coordinates:
            x1, y1 = lm_list[8][1], lm_list[8][2]
            
            # Point #12 is the tip of your middle finger
            x2, y2 = lm_list[12][1], lm_list[12][2]

            # CHECK FINGER STATUS: 
            # In MediaPipe, if the tip is higher up the screen than the joint below it, the finger is UP.
            index_finger_up = lm_list[8][2] < lm_list[6][2]
            middle_finger_up = lm_list[12][2] < lm_list[10][2]

            # Mode A: Drawing Mode (Index finger is UP, Middle finger is DOWN)
            if index_finger_up and not middle_finger_up:
                # Draw a small circle on your finger tip to show it's tracking
                cv2.circle(img, (x1, y1), 10, paint_board.brush_color, cv2.FILLED)
                
                # Call our PaintCanvas draw method
                paint_board.draw(img, x1, y1)

            # Mode B: Selection/Hover Mode (Both Index and Middle fingers are UP)
            # This allows you to move your hand around without drawing lines everywhere
            elif index_finger_up and middle_finger_up:
                paint_board.reset_tracking() # Stop connecting lines
                # Draw a different colored circle to show you are in "Selection Mode"
                cv2.circle(img, (x1, y1), 10, (0, 255, 255), cv2.FILLED) 

        else:
            # If no hand is visible on screen, reset tracking so it doesn't make messy random lines
            paint_board.reset_tracking()

        # Merge our drawn canvas lines with our live webcam video stream
        final_img = paint_board.merge_with_feed(img)

        # Display the final output in a window named "AI Touchless Drawing Board"
        cv2.imshow("AI Touchless Drawing Board", final_img)

        # 4. Keyboard Break shortcut: If you press the 'q' key, break out of the loop
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    # Clean up and close all windows once the loop finishes
    cap.release()
    cv2.destroyAllWindows()

# This statement ensures our main function runs when we execute this file
if __name__ == "__main__":
    main()