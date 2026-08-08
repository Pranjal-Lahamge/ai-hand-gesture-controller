import cv2
import mediapipe as mp
import random
import math
import time

MODEL_PATH = "models/hand_landmarker.task"

# =========================================================
# MEDIAPIPE SETUP
# =========================================================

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

# =========================================================
# GAME VARIABLES
# =========================================================

board = [
    ["", "", ""],
    ["", "", ""],
    ["", "", ""]
]

player_turn = True
game_over = False
winner = ""

# Pinch
pinch_threshold = 0.045
pinch_active = False

# Prevent accidental repeated moves
last_move_time = 0
move_cooldown = 0.6

# Computer delay
computer_move_time = 0

# =========================================================
# CHECK WINNER
# =========================================================

def check_winner():

    # Rows
    for row in board:
        if row[0] != "" and row[0] == row[1] == row[2]:
            return row[0]

    # Columns
    for col in range(3):
        if (
            board[0][col] != ""
            and board[0][col] == board[1][col] == board[2][col]
        ):
            return board[0][col]

    # Main diagonal
    if (
        board[0][0] != ""
        and board[0][0] == board[1][1] == board[2][2]
    ):
        return board[0][0]

    # Other diagonal
    if (
        board[0][2] != ""
        and board[0][2] == board[1][1] == board[2][0]
    ):
        return board[0][2]

    # Draw
    if all(
        board[row][col] != ""
        for row in range(3)
        for col in range(3)
    ):
        return "DRAW"

    return ""


# =========================================================
# SMART COMPUTER MOVE
# =========================================================

def computer_move():

    # -----------------------------------------------------
    # 1. TRY TO WIN
    # -----------------------------------------------------

    for row in range(3):
        for col in range(3):

            if board[row][col] == "":

                board[row][col] = "O"

                if check_winner() == "O":
                    return

                board[row][col] = ""

    # -----------------------------------------------------
    # 2. BLOCK PLAYER
    # -----------------------------------------------------

    for row in range(3):
        for col in range(3):

            if board[row][col] == "":

                board[row][col] = "X"

                if check_winner() == "X":

                    board[row][col] = "O"
                    return

                board[row][col] = ""

    # -----------------------------------------------------
    # 3. TAKE CENTER
    # -----------------------------------------------------

    if board[1][1] == "":
        board[1][1] = "O"
        return

    # -----------------------------------------------------
    # 4. TAKE CORNER
    # -----------------------------------------------------

    corners = [
        (0, 0),
        (0, 2),
        (2, 0),
        (2, 2)
    ]

    random.shuffle(corners)

    for row, col in corners:

        if board[row][col] == "":
            board[row][col] = "O"
            return

    # -----------------------------------------------------
    # 5. TAKE ANY EMPTY CELL
    # -----------------------------------------------------

    empty_cells = []

    for row in range(3):
        for col in range(3):

            if board[row][col] == "":
                empty_cells.append((row, col))

    if empty_cells:

        row, col = random.choice(empty_cells)
        board[row][col] = "O"


# =========================================================
# RESET GAME
# =========================================================

def reset_game():

    global board
    global player_turn
    global game_over
    global winner
    global pinch_active
    global last_move_time
    global computer_move_time

    board = [
        ["", "", ""],
        ["", "", ""],
        ["", "", ""]
    ]

    player_turn = True
    game_over = False
    winner = ""

    pinch_active = False
    last_move_time = 0
    computer_move_time = 0


# =========================================================
# WEBCAM
# =========================================================

cap = cv2.VideoCapture(0)

if not cap.isOpened():

    print("Could not access webcam.")
    exit()


# =========================================================
# MEDIAPIPE HAND LANDMARKER
# =========================================================

with HandLandmarker.create_from_options(options) as landmarker:

    frame_timestamp = 0

    while True:

        # -------------------------------------------------
        # READ CAMERA
        # -------------------------------------------------

        success, frame = cap.read()

        if not success:

            print("Could not read webcam frame.")
            break

        # Mirror camera
        frame = cv2.flip(frame, 1)

        frame_height, frame_width = frame.shape[:2]

        # =================================================
        # BOARD SETTINGS
        # =================================================

        board_size = min(
            400,
            frame_height - 100,
            frame_width - 100
        )

        board_x = (frame_width - board_size) // 2
        board_y = (frame_height - board_size) // 2

        cell_size = board_size // 3

        # =================================================
        # MEDIA PIPE INPUT
        # =================================================

        rgb_frame = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2RGB
        )

        mp_image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=rgb_frame
        )

        # =================================================
        # HAND DETECTION
        # =================================================

        result = landmarker.detect_for_video(
            mp_image,
            frame_timestamp
        )

        frame_timestamp += 33

        # =================================================
        # DEFAULT VALUES
        # =================================================

        hovered_row = -1
        hovered_col = -1

        index_x = -1
        index_y = -1

        current_pinch = False

        # =================================================
        # HAND FOUND
        # =================================================

        if result.hand_landmarks:

            hand = result.hand_landmarks[0]

            # -------------------------------------------------
            # DRAW 21 LANDMARKS
            # -------------------------------------------------

            for landmark in hand:

                x = int(
                    landmark.x * frame_width
                )

                y = int(
                    landmark.y * frame_height
                )

                cv2.circle(
                    frame,
                    (x, y),
                    5,
                    (0, 255, 0),
                    -1
                )

            # -------------------------------------------------
            # INDEX FINGER
            # -------------------------------------------------

            index_tip = hand[8]

            index_x = int(
                index_tip.x * frame_width
            )

            index_y = int(
                index_tip.y * frame_height
            )

            # Highlight fingertip
            cv2.circle(
                frame,
                (index_x, index_y),
                12,
                (0, 255, 255),
                -1
            )

            # -------------------------------------------------
            # FIND HOVERED CELL
            # -------------------------------------------------

            if (
                board_x <= index_x < board_x + board_size
                and
                board_y <= index_y < board_y + board_size
            ):

                hovered_col = (
                    index_x - board_x
                ) // cell_size

                hovered_row = (
                    index_y - board_y
                ) // cell_size

                # Safety check
                if not (
                    0 <= hovered_row < 3
                    and
                    0 <= hovered_col < 3
                ):

                    hovered_row = -1
                    hovered_col = -1

            # -------------------------------------------------
            # PINCH DETECTION
            # -------------------------------------------------

            thumb_tip = hand[4]

            distance = math.sqrt(
                (thumb_tip.x - index_tip.x) ** 2
                +
                (thumb_tip.y - index_tip.y) ** 2
            )

            current_pinch = (
                distance < pinch_threshold
            )

            # -------------------------------------------------
            # PLAYER MOVE
            # -------------------------------------------------

            current_time = time.time()

            if (
                current_pinch
                and not pinch_active
                and player_turn
                and not game_over
                and hovered_row != -1
                and hovered_col != -1
                and current_time - last_move_time > move_cooldown
            ):

                row = int(hovered_row)
                col = int(hovered_col)

                # Only empty cell
                if board[row][col] == "":

                    # Place X
                    board[row][col] = "X"

                    last_move_time = current_time

                    # Check player result
                    result_game = check_winner()

                    if result_game != "":

                        winner = result_game
                        game_over = True

                    else:

                        # Start computer turn
                        player_turn = False

                        computer_move_time = (
                            time.time() + 1.5
                        )

                pinch_active = True

            # -------------------------------------------------
            # PINCH RELEASE
            # -------------------------------------------------

            if not current_pinch:

                pinch_active = False

        # =================================================
        # COMPUTER TURN
        # =================================================

        if (
            not player_turn
            and not game_over
            and computer_move_time > 0
            and time.time() >= computer_move_time
        ):

            # Computer makes its move
            computer_move()

            # Check computer result
            result_game = check_winner()

            if result_game != "":

                winner = result_game
                game_over = True

            else:

                player_turn = True

            # Reset timer
            computer_move_time = 0

        # =================================================
        # HIGHLIGHT CURRENT CELL
        # =================================================

        if (
            0 <= hovered_row < 3
            and
            0 <= hovered_col < 3
        ):

            highlight_x1 = (
                board_x
                + hovered_col * cell_size
            )

            highlight_y1 = (
                board_y
                + hovered_row * cell_size
            )

            highlight_x2 = (
                highlight_x1
                + cell_size
            )

            highlight_y2 = (
                highlight_y1
                + cell_size
            )

            # Highlight only empty cells
            if board[hovered_row][hovered_col] == "":

                overlay = frame.copy()

                cv2.rectangle(
                    overlay,
                    (highlight_x1, highlight_y1),
                    (highlight_x2, highlight_y2),
                    (0, 255, 255),
                    -1
                )

                frame = cv2.addWeighted(
                    overlay,
                    0.20,
                    frame,
                    0.80,
                    0
                )

                cv2.rectangle(
                    frame,
                    (highlight_x1, highlight_y1),
                    (highlight_x2, highlight_y2),
                    (0, 255, 255),
                    4
                )

        # =================================================
        # DRAW BOARD
        # =================================================

        for i in range(1, 3):

            x = board_x + i * cell_size

            cv2.line(
                frame,
                (x, board_y),
                (x, board_y + board_size),
                (255, 255, 255),
                3
            )

            y = board_y + i * cell_size

            cv2.line(
                frame,
                (board_x, y),
                (board_x + board_size, y),
                (255, 255, 255),
                3
            )

        # Outer border
        cv2.rectangle(
            frame,
            (board_x, board_y),
            (
                board_x + board_size,
                board_y + board_size
            ),
            (255, 255, 255),
            3
        )

        # =================================================
        # DRAW X AND O
        # =================================================

        for row in range(3):

            for col in range(3):

                center_x = (
                    board_x
                    + col * cell_size
                    + cell_size // 2
                )

                center_y = (
                    board_y
                    + row * cell_size
                    + cell_size // 2
                )

                # X
                if board[row][col] == "X":

                    offset = cell_size // 4

                    cv2.line(
                        frame,
                        (
                            center_x - offset,
                            center_y - offset
                        ),
                        (
                            center_x + offset,
                            center_y + offset
                        ),
                        (0, 0, 255),
                        6
                    )

                    cv2.line(
                        frame,
                        (
                            center_x + offset,
                            center_y - offset
                        ),
                        (
                            center_x - offset,
                            center_y + offset
                        ),
                        (0, 0, 255),
                        6
                    )

                # O
                elif board[row][col] == "O":

                    cv2.circle(
                        frame,
                        (center_x, center_y),
                        cell_size // 4,
                        (255, 0, 0),
                        6
                    )

        # =================================================
        # STATUS TEXT
        # =================================================

        if game_over:

            if winner == "X":
                message = "YOU WIN!"

            elif winner == "O":
                message = "COMPUTER WINS!"

            else:
                message = "DRAW!"

            cv2.putText(
                frame,
                message,
                (20, frame_height - 50),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0, 255, 255),
                3
            )

            cv2.putText(
                frame,
                "Press R to restart",
                (20, frame_height - 15),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 255),
                2
            )

        elif not player_turn:

            cv2.putText(
                frame,
                "COMPUTER THINKING...",
                (20, frame_height - 20),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 255),
                2
            )

        elif current_pinch:

            cv2.putText(
                frame,
                "PINCH - SELECT",
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 0),
                3
            )

        elif hovered_row != -1:

            cv2.putText(
                frame,
                "CELL SELECTED - PINCH",
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 255),
                2
            )

        else:

            cv2.putText(
                frame,
                "MOVE INDEX FINGER",
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 255),
                2
            )

        # =================================================
        # SHOW CAMERA
        # =================================================

        cv2.imshow(
            "AI Hand Gesture - Tic Tac Toe",
            frame
        )

        key = cv2.waitKey(1) & 0xFF

        # Q = quit
        if key == ord("q"):
            break

        # R = restart
        if key == ord("r"):
            reset_game()


# =========================================================
# CLEANUP
# =========================================================

cap.release()
cv2.destroyAllWindows()