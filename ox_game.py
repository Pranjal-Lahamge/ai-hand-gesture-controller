import cv2
import mediapipe as mp
import random
import math
import time
import pyautogui


MODEL_PATH = "models/hand_landmarker.task"


# =========================================================
# MEDIAPIPE SETUP
# =========================================================

BaseOptions = mp.tasks.BaseOptions
HandLandmarker = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
VisionRunningMode = mp.tasks.vision.RunningMode


options = HandLandmarkerOptions(
    base_options=BaseOptions(
        model_asset_path=MODEL_PATH
    ),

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


# None = menu
# 1player = player vs computer
# 2player = player vs player

game_mode = None


# X always starts

current_player = "X"


game_over = False

winner = ""


# =========================================================
# PINCH SETTINGS
# =========================================================

# Pinch must become smaller than this
# to START a pinch.

pinch_start_threshold = 0.045


# Pinch must become larger than this
# to RELEASE the pinch.

pinch_release_threshold = 0.070


# Current pinch state

pinch_active = False


# Time for which fingers must stay close
# before we accept the pinch.

pinch_hold_time = 0.12


# When pinch starts

pinch_candidate_time = 0


# Prevent another move until release

pinch_consumed = False


# =========================================================
# MOVE COOLDOWN
# =========================================================

last_move_time = 0

move_cooldown = 0.5


# =========================================================
# COMPUTER DELAY
# =========================================================

computer_move_time = 0


# =========================================================
# CHECK WINNER
# =========================================================

def check_winner():

    # -----------------------------------------------------
    # ROWS
    # -----------------------------------------------------

    for row in board:

        if (
            row[0] != ""
            and row[0] == row[1]
            and row[1] == row[2]
        ):
            return row[0]


    # -----------------------------------------------------
    # COLUMNS
    # -----------------------------------------------------

    for col in range(3):

        if (
            board[0][col] != ""
            and board[0][col] == board[1][col]
            and board[1][col] == board[2][col]
        ):
            return board[0][col]


    # -----------------------------------------------------
    # MAIN DIAGONAL
    # -----------------------------------------------------

    if (
        board[0][0] != ""
        and board[0][0] == board[1][1]
        and board[1][1] == board[2][2]
    ):
        return board[0][0]


    # -----------------------------------------------------
    # OTHER DIAGONAL
    # -----------------------------------------------------

    if (
        board[0][2] != ""
        and board[0][2] == board[1][1]
        and board[1][1] == board[2][0]
    ):
        return board[0][2]


    # -----------------------------------------------------
    # CHECK DRAW
    # -----------------------------------------------------

    for row in range(3):

        for col in range(3):

            if board[row][col] == "":
                return ""


    return "DRAW"


# =========================================================
# SMART COMPUTER MOVE
# =========================================================

def computer_move():

    # =====================================================
    # 1. CAN COMPUTER WIN?
    # =====================================================

    for row in range(3):

        for col in range(3):

            if board[row][col] == "":

                board[row][col] = "O"

                if check_winner() == "O":

                    return

                board[row][col] = ""


    # =====================================================
    # 2. CAN PLAYER WIN?
    # =====================================================

    for row in range(3):

        for col in range(3):

            if board[row][col] == "":

                board[row][col] = "X"

                if check_winner() == "X":

                    board[row][col] = "O"

                    return

                board[row][col] = ""


    # =====================================================
    # 3. TAKE CENTER
    # =====================================================

    if board[1][1] == "":

        board[1][1] = "O"

        return


    # =====================================================
    # 4. TAKE CORNER
    # =====================================================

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


    # =====================================================
    # 5. TAKE ANY EMPTY CELL
    # =====================================================

    empty_cells = []


    for row in range(3):

        for col in range(3):

            if board[row][col] == "":

                empty_cells.append(
                    (row, col)
                )


    if empty_cells:

        row, col = random.choice(
            empty_cells
        )

        board[row][col] = "O"


# =========================================================
# RESET GAME
# =========================================================

def reset_game():

    global board
    global current_player
    global game_over
    global winner

    global pinch_active
    global pinch_candidate_time
    global pinch_consumed

    global last_move_time
    global computer_move_time


    board = [
        ["", "", ""],
        ["", "", ""],
        ["", "", ""]
    ]


    current_player = "X"

    game_over = False

    winner = ""


    # Reset pinch completely

    pinch_active = False

    pinch_candidate_time = 0

    pinch_consumed = False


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
# MEDIAPIPE
# =========================================================

with HandLandmarker.create_from_options(
    options
) as landmarker:

    frame_timestamp = 0


    while True:

        # =================================================
        # READ FRAME
        # =================================================

        success, frame = cap.read()


        if not success:

            print("Could not read webcam frame.")

            break


        # Mirror camera

        frame = cv2.flip(
            frame,
            1
        )


        frame_height, frame_width = frame.shape[:2]


        # =================================================
        # MODE SELECTION SCREEN
        # =================================================

        if game_mode is None:

            frame[:] = (
                30,
                30,
                30
            )


            # -------------------------------------------------
            # TITLE
            # -------------------------------------------------

            cv2.putText(
                frame,
                "AI HAND GESTURE",
                (
                    frame_width // 2 - 220,
                    120
                ),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.4,
                (0, 255, 255),
                3
            )


            cv2.putText(
                frame,
                "TIC TAC TOE",
                (
                    frame_width // 2 - 190,
                    175
                ),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.2,
                (255, 255, 255),
                3
            )


            # -------------------------------------------------
            # 1 PLAYER
            # -------------------------------------------------

            button1_x1 = (
                frame_width // 2 - 170
            )

            button1_y1 = 240

            button1_x2 = (
                frame_width // 2 + 170
            )

            button1_y2 = 310


            cv2.rectangle(
                frame,
                (
                    button1_x1,
                    button1_y1
                ),
                (
                    button1_x2,
                    button1_y2
                ),
                (0, 180, 0),
                -1
            )


            cv2.putText(
                frame,
                "1 PLAYER",
                (
                    frame_width // 2 - 100,
                    287
                ),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (255, 255, 255),
                2
            )


            # -------------------------------------------------
            # 2 PLAYERS
            # -------------------------------------------------

            button2_x1 = (
                frame_width // 2 - 170
            )

            button2_y1 = 350

            button2_x2 = (
                frame_width // 2 + 170
            )

            button2_y2 = 420


            cv2.rectangle(
                frame,
                (
                    button2_x1,
                    button2_y1
                ),
                (
                    button2_x2,
                    button2_y2
                ),
                (180, 100, 0),
                -1
            )


            cv2.putText(
                frame,
                "2 PLAYERS",
                (
                    frame_width // 2 - 110,
                    397
                ),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (255, 255, 255),
                2
            )


            cv2.putText(
                frame,
                "Press 1 or 2",
                (
                    frame_width // 2 - 100,
                    490
                ),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (200, 200, 200),
                2
            )


            # -------------------------------------------------
            # SHOW MENU
            # -------------------------------------------------

            cv2.imshow(
                "AI Hand Gesture - Tic Tac Toe",
                frame
            )


            key = cv2.waitKey(1) & 0xFF


            # 1 PLAYER

            if key == ord("1"):

                game_mode = "1player"

                reset_game()


            # 2 PLAYERS

            elif key == ord("2"):

                game_mode = "2player"

                reset_game()


            # QUIT

            elif key == ord("q"):

                break


            continue


        # =================================================
        # BOARD SIZE
        # =================================================

        board_size = min(
            500,
            frame_height - 100,
            frame_width - 100
        )


        board_x = (
            frame_width - board_size
        ) // 2


        board_y = (
            frame_height - board_size
        ) // 2


        cell_size = board_size // 3


        # =================================================
        # MEDIAPIPE IMAGE
        # =================================================

        rgb_frame = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2RGB
        )


        mp_image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=rgb_frame
        )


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

        current_pinch = False


        # =================================================
        # HAND DETECTED
        # =================================================

        if result.hand_landmarks:

            hand = result.hand_landmarks[0]


            # -------------------------------------------------
            # DRAW HAND LANDMARKS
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


            cv2.circle(
                frame,
                (
                    index_x,
                    index_y
                ),
                12,
                (0, 255, 255),
                -1
            )


            # =================================================
            # FIND HOVERED CELL
            # =================================================

            if (
                board_x <= index_x <
                board_x + board_size

                and

                board_y <= index_y <
                board_y + board_size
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


            # =================================================
            # PINCH DETECTION
            # =================================================

            thumb_tip = hand[4]


            distance = math.sqrt(

                (
                    thumb_tip.x
                    - index_tip.x
                ) ** 2

                +

                (
                    thumb_tip.y
                    - index_tip.y
                ) ** 2

            )


            current_time = time.time()


            # =================================================
            # PINCH START
            # =================================================

            if not pinch_active:

                if distance < pinch_start_threshold:

                    # Start timing the pinch

                    if pinch_candidate_time == 0:

                        pinch_candidate_time = (
                            current_time
                        )


                    # Has the pinch stayed closed
                    # long enough?

                    elif (
                        current_time
                        - pinch_candidate_time
                        >= pinch_hold_time
                    ):

                        current_pinch = True


                else:

                    # Fingers moved apart before
                    # pinch was accepted.

                    pinch_candidate_time = 0


            # =================================================
            # PINCH IS ALREADY ACTIVE
            # =================================================

            else:

                # Keep pinch active while fingers
                # are within release threshold.

                if (
                    distance
                    < pinch_release_threshold
                ):

                    current_pinch = True

                else:

                    # Fingers released.

                    pinch_active = False

                    pinch_consumed = False

                    pinch_candidate_time = 0


            # =================================================
            # ACCEPT ONE PINCH
            # =================================================

            if (
                current_pinch
                and not pinch_active
            ):

                # Immediately mark it active.

                pinch_active = True

                pinch_consumed = True


                # =================================================
                # PLACE X / O
                # =================================================

                if (
                    not game_over
                    and current_player in ["X", "O"]
                    and hovered_row != -1
                    and hovered_col != -1
                    and board[
                        hovered_row
                    ][
                        hovered_col
                    ] == ""
                    and (
                        current_time
                        - last_move_time
                        > move_cooldown
                    )
                ):

                    # -----------------------------------------
                    # PLACE CURRENT PLAYER
                    # -----------------------------------------

                    board[
                        hovered_row
                    ][
                        hovered_col
                    ] = current_player


                    last_move_time = current_time


                    # -----------------------------------------
                    # CHECK RESULT
                    # -----------------------------------------

                    result_game = check_winner()


                    if result_game != "":

                        winner = result_game

                        game_over = True


                    else:

                        # -------------------------------------
                        # CHANGE TURN
                        # -------------------------------------

                        if current_player == "X":

                            current_player = "O"

                        else:

                            current_player = "X"


                        # -------------------------------------
                        # COMPUTER MODE
                        # -------------------------------------

                        if (
                            game_mode == "1player"
                            and current_player == "O"
                        ):

                            computer_move_time = (
                                time.time() + 1.5
                            )


        else:

            # =================================================
            # HAND LOST
            # =================================================

            # IMPORTANT:
            # Do NOT keep the pinch active if
            # MediaPipe loses the hand.

            pinch_active = False

            pinch_consumed = False

            pinch_candidate_time = 0


        # =================================================
        # COMPUTER TURN
        # =================================================

        if (
            game_mode == "1player"
            and current_player == "O"
            and not game_over
            and computer_move_time > 0
            and time.time() >= computer_move_time
        ):

            computer_move()


            result_game = check_winner()


            if result_game != "":

                winner = result_game

                game_over = True


            else:

                current_player = "X"


            computer_move_time = 0


        # =================================================
        # HOVER HIGHLIGHT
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


            # Only highlight empty cell

            if board[
                hovered_row
            ][
                hovered_col
            ] == "":

                overlay = frame.copy()


                cv2.rectangle(
                    overlay,
                    (
                        highlight_x1,
                        highlight_y1
                    ),
                    (
                        highlight_x2,
                        highlight_y2
                    ),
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
                    (
                        highlight_x1,
                        highlight_y1
                    ),
                    (
                        highlight_x2,
                        highlight_y2
                    ),
                    (0, 255, 255),
                    4
                )


        # =================================================
        # DRAW BOARD
        # =================================================

        for i in range(1, 3):

            x = (
                board_x
                + i * cell_size
            )


            cv2.line(
                frame,
                (
                    x,
                    board_y
                ),
                (
                    x,
                    board_y + board_size
                ),
                (255, 255, 255),
                3
            )


            y = (
                board_y
                + i * cell_size
            )


            cv2.line(
                frame,
                (
                    board_x,
                    y
                ),
                (
                    board_x + board_size,
                    y
                ),
                (255, 255, 255),
                3
            )


        # Outer border

        cv2.rectangle(
            frame,
            (
                board_x,
                board_y
            ),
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


                # -------------------------------------------------
                # X
                # -------------------------------------------------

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


                # -------------------------------------------------
                # O
                # -------------------------------------------------

                elif board[row][col] == "O":

                    cv2.circle(
                        frame,
                        (
                            center_x,
                            center_y
                        ),
                        cell_size // 4,
                        (255, 0, 0),
                        6
                    )


        # =================================================
        # STATUS
        # =================================================

        if game_over:

            if winner == "X":

                message = "X WINS!"

            elif winner == "O":

                message = "O WINS!"

            else:

                message = "DRAW!"


            cv2.putText(
                frame,
                message,
                (
                    20,
                    frame_height - 50
                ),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0, 255, 255),
                3
            )


        elif (
            game_mode == "1player"
            and current_player == "O"
        ):

            cv2.putText(
                frame,
                "COMPUTER THINKING...",
                (
                    20,
                    40
                ),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 255),
                2
            )


        else:

            cv2.putText(
                frame,
                "PLAYER "
                + current_player
                + " TURN",
                (
                    20,
                    40
                ),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (255, 255, 255),
                2
            )


        # =================================================
        # PINCH STATUS
        # =================================================

        if pinch_active:

            cv2.putText(
                frame,
                "PINCH ACTIVE",
                (
                    20,
                    75
                ),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 0),
                2
            )


        # =================================================
        # CONTROLS
        # =================================================

        cv2.putText(
            frame,
            "R = Restart    M = Menu    Q = Quit",
            (
                20,
                frame_height - 15
            ),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (200, 200, 200),
            2
        )


        # =================================================
        # SHOW
        # =================================================

        cv2.imshow(
            "AI Hand Gesture - Tic Tac Toe",
            frame
        )


        key = cv2.waitKey(1) & 0xFF


        # =================================================
        # QUIT
        # =================================================

        if key == ord("q"):

            break


        # =================================================
        # RESTART
        # =================================================

        if key == ord("r"):

            reset_game()


        # =================================================
        # MENU
        # =================================================

        if key == ord("m"):

            game_mode = None

            reset_game()


# =========================================================
# CLEANUP
# =========================================================

cap.release()

cv2.destroyAllWindows()