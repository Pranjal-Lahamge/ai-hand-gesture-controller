import cv2
import mediapipe as mp
import pyautogui
import math

MODEL_PATH = "models/hand_landmarker.task"

# -----------------------------
# MediaPipe setup
# -----------------------------

BaseOptions = mp.tasks.BaseOptions
HandLandmarker = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
VisionRunningMode = mp.tasks.vision.RunningMode

options = HandLandmarkerOptions(
    base_options=BaseOptions(model_asset_path=MODEL_PATH),
    running_mode=VisionRunningMode.VIDEO,
    num_hands=1,
    min_hand_detection_confidence=0.7,
    min_hand_presence_confidence=0.7,
    min_tracking_confidence=0.7
)

# -----------------------------
# Screen setup
# -----------------------------

screen_width, screen_height = pyautogui.size()

smooth_factor = 0.25

previous_x = screen_width // 2
previous_y = screen_height // 2

# Pinch settings
pinch_threshold = 0.05
pinch_active = False

# Camera control margin
frame_margin = 80

# -----------------------------
# Webcam
# -----------------------------

cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Could not access webcam.")
    exit()

# -----------------------------
# Hand detector
# -----------------------------

with HandLandmarker.create_from_options(options) as landmarker:

    frame_timestamp = 0

    while True:

        success, frame = cap.read()

        if not success:
            print("Could not read webcam frame.")
            break

        # Mirror camera
        frame = cv2.flip(frame, 1)

        frame_height, frame_width = frame.shape[:2]

        # -----------------------------
        # Convert BGR -> RGB
        # -----------------------------

        rgb_frame = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2RGB
        )

        mp_image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=rgb_frame
        )

        # -----------------------------
        # Detect hand
        # -----------------------------

        result = landmarker.detect_for_video(
            mp_image,
            frame_timestamp
        )

        frame_timestamp += 33

        # -----------------------------
        # If hand detected
        # -----------------------------

        if result.hand_landmarks:

            hand = result.hand_landmarks[0]

            # =================================================
            # DRAW ALL 21 HAND LANDMARKS
            # =================================================

            for landmark in hand:

                x = int(landmark.x * frame_width)
                y = int(landmark.y * frame_height)

                cv2.circle(
                    frame,
                    (x, y),
                    5,
                    (0, 255, 0),
                    -1
                )

            # -----------------------------
            # Draw connections between landmarks
            # -----------------------------

            connections = [
                (0, 1), (1, 2), (2, 3), (3, 4),
                (0, 5), (5, 6), (6, 7), (7, 8),
                (0, 9), (9, 10), (10, 11), (11, 12),
                (0, 13), (13, 14), (14, 15), (15, 16),
                (0, 17), (17, 18), (18, 19), (19, 20),
                (5, 9), (9, 13), (13, 17)
            ]

            for start, end in connections:

                start_x = int(hand[start].x * frame_width)
                start_y = int(hand[start].y * frame_height)

                end_x = int(hand[end].x * frame_width)
                end_y = int(hand[end].y * frame_height)

                cv2.line(
                    frame,
                    (start_x, start_y),
                    (end_x, end_y),
                    (255, 0, 0),
                    2
                )

            # =================================================
            # INDEX FINGER
            # =================================================

            index_tip = hand[8]

            camera_x = int(
                index_tip.x * frame_width
            )

            camera_y = int(
                index_tip.y * frame_height
            )

            # Highlight index fingertip
            cv2.circle(
                frame,
                (camera_x, camera_y),
                10,
                (0, 255, 255),
                -1
            )

            # =================================================
            # CURSOR MOVEMENT
            # =================================================

            screen_x = (
                (camera_x - frame_margin)
                * screen_width
                / (frame_width - 2 * frame_margin)
            )

            screen_y = (
                (camera_y - frame_margin)
                * screen_height
                / (frame_height - 2 * frame_margin)
            )

            # Keep cursor inside screen
            screen_x = max(
                0,
                min(screen_width - 1, screen_x)
            )

            screen_y = max(
                0,
                min(screen_height - 1, screen_y)
            )

            # -----------------------------
            # Smooth movement
            # -----------------------------

            current_x = (
                previous_x
                + (screen_x - previous_x)
                * smooth_factor
            )

            current_y = (
                previous_y
                + (screen_y - previous_y)
                * smooth_factor
            )

            # Move actual mouse
            pyautogui.moveTo(
                int(current_x),
                int(current_y),
                _pause=False
            )

            previous_x = current_x
            previous_y = current_y

            # =================================================
            # PINCH DETECTION
            # =================================================

            thumb_tip = hand[4]
            index_tip = hand[8]

            # Distance between thumb and index
            distance = math.sqrt(
                (thumb_tip.x - index_tip.x) ** 2
                + (thumb_tip.y - index_tip.y) ** 2
            )

            # -----------------------------
            # Pinch starts
            # -----------------------------

            if distance < pinch_threshold:

                if not pinch_active:

                    pyautogui.click()

                    pinch_active = True

            # -----------------------------
            # Pinch released
            # -----------------------------

            else:

                pinch_active = False

            # =================================================
            # PINCH VISUALIZATION
            # =================================================

            thumb_x = int(
                thumb_tip.x * frame_width
            )

            thumb_y = int(
                thumb_tip.y * frame_height
            )

            index_x = int(
                index_tip.x * frame_width
            )

            index_y = int(
                index_tip.y * frame_height
            )

            if pinch_active:

                # Draw line between thumb and index
                cv2.line(
                    frame,
                    (thumb_x, thumb_y),
                    (index_x, index_y),
                    (0, 255, 0),
                    4
                )

                cv2.putText(
                    frame,
                    "PINCH - CLICK",
                    (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1,
                    (0, 255, 0),
                    3
                )

            else:

                cv2.putText(
                    frame,
                    "MOVE",
                    (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1,
                    (255, 255, 255),
                    2
                )

        # =================================================
        # DISPLAY CAMERA
        # =================================================

        cv2.imshow(
            "AI Hand Gesture Controller",
            frame
        )

        # Press Q to quit
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

# -----------------------------
# Cleanup
# -----------------------------

cap.release()
cv2.destroyAllWindows()