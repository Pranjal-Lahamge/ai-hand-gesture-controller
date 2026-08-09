import cv2
import mediapipe as mp
import numpy as np
import random
import math
import time


# ============================================================
# SETTINGS
# ============================================================

MODEL_PATH = "models/hand_landmarker.task"

# Puzzle
GRID_SIZE = 3
PUZZLE_SIZE = 660

# Camera display
CAMERA_WIDTH = 480
CAMERA_HEIGHT = 360

# Pinch detection
PINCH_THRESHOLD = 0.055

# Time between two pinch actions
PINCH_COOLDOWN = 0.8


# ============================================================
# MEDIAPIPE SETUP
# ============================================================

BaseOptions = mp.tasks.BaseOptions

HandLandmarker = mp.tasks.vision.HandLandmarker

HandLandmarkerOptions = (
    mp.tasks.vision.HandLandmarkerOptions
)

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


# ============================================================
# CAMERA
# ============================================================

cap = cv2.VideoCapture(0)

if not cap.isOpened():

    print("Could not access webcam.")

    exit()


# ============================================================
# HELPER FUNCTIONS
# ============================================================

def create_tiles(image):
    """
    Divide the captured square image into 9 equal pieces.
    """

    tiles = []

    tile_size = image.shape[0] // GRID_SIZE

    for row in range(GRID_SIZE):

        for col in range(GRID_SIZE):

            y1 = row * tile_size
            y2 = (row + 1) * tile_size

            x1 = col * tile_size
            x2 = (col + 1) * tile_size

            tile = image[
                y1:y2,
                x1:x2
            ].copy()

            tile = cv2.resize(
                tile,
                (
                    PUZZLE_SIZE // GRID_SIZE,
                    PUZZLE_SIZE // GRID_SIZE
                )
            )

            tiles.append(tile)

    return tiles


# ============================================================

def shuffle_tiles(tiles):
    """
    Shuffle puzzle pieces.

    Keep shuffling until the puzzle is
    actually different from the solved state.
    """

    shuffled = tiles.copy()

    while True:

        random.shuffle(shuffled)

        different = False

        for i in range(len(shuffled)):

            if not np.array_equal(
                shuffled[i],
                tiles[i]
            ):

                different = True
                break

        if different:
            break

    return shuffled


# ============================================================

def draw_puzzle(canvas, tiles):
    """
    Draw the 3x3 puzzle.
    """

    tile_size = PUZZLE_SIZE // GRID_SIZE

    for index, tile in enumerate(tiles):

        row = index // GRID_SIZE
        col = index % GRID_SIZE

        x = col * tile_size
        y = row * tile_size

        canvas[
            y:y + tile_size,
            x:x + tile_size
        ] = tile

        # Tile border
        cv2.rectangle(
            canvas,

            (x, y),

            (
                x + tile_size,
                y + tile_size
            ),

            (255, 255, 255),

            2
        )


# ============================================================

def get_tile_from_position(x, y):
    """
    Convert puzzle coordinates
    into a tile number.
    """

    if x < 0 or x >= PUZZLE_SIZE:
        return None

    if y < 0 or y >= PUZZLE_SIZE:
        return None

    tile_size = PUZZLE_SIZE // GRID_SIZE

    col = x // tile_size
    row = y // tile_size

    index = row * GRID_SIZE + col

    return index


# ============================================================

def is_solved(tiles, original_tiles):
    """
    Check whether every piece is in
    its original position.
    """

    if tiles is None or original_tiles is None:
        return False

    for i in range(len(tiles)):

        if not np.array_equal(
            tiles[i],
            original_tiles[i]
        ):

            return False

    return True


# ============================================================

def distance_between_points(p1, p2):
    """
    Calculate distance between two
    MediaPipe landmark points.
    """

    return math.sqrt(
        (p1.x - p2.x) ** 2
        +
        (p1.y - p2.y) ** 2
    )


# ============================================================
# VARIABLES
# ============================================================

captured_image = None

original_tiles = None

tiles = None

puzzle_started = False

selected_tile = None

last_pinch_time = 0

message = "Press C to capture"

# NEW:
# True when puzzle has been completed
game_finished = False


# ============================================================
# MEDIAPIPE
# ============================================================

with HandLandmarker.create_from_options(options) as landmarker:

    frame_timestamp = 0

    while True:

        # ====================================================
        # READ CAMERA
        # ====================================================

        success, frame = cap.read()

        if not success:

            print("Could not read webcam frame.")

            break


        # Mirror camera
        frame = cv2.flip(frame, 1)

        camera_height, camera_width = frame.shape[:2]


        # ====================================================
        # CAMERA DISPLAY
        # ====================================================

        camera_display = cv2.resize(
            frame,
            (
                CAMERA_WIDTH,
                CAMERA_HEIGHT
            )
        )


        # ====================================================
        # CAPTURE AREA
        # ====================================================

        capture_size = min(
            camera_width,
            camera_height
        ) - 80

        capture_x1 = (
            camera_width - capture_size
        ) // 2

        capture_y1 = (
            camera_height - capture_size
        ) // 2

        capture_x2 = (
            capture_x1 + capture_size
        )

        capture_y2 = (
            capture_y1 + capture_size
        )


        # Draw capture box
        cv2.rectangle(
            camera_display,

            (
                int(
                    capture_x1
                    * CAMERA_WIDTH
                    / camera_width
                ),

                int(
                    capture_y1
                    * CAMERA_HEIGHT
                    / camera_height
                )
            ),

            (
                int(
                    capture_x2
                    * CAMERA_WIDTH
                    / camera_width
                ),

                int(
                    capture_y2
                    * CAMERA_HEIGHT
                    / camera_height
                )
            ),

            (0, 255, 255),

            3
        )


        # ====================================================
        # MEDIAPIPE IMAGE
        # ====================================================

        rgb_frame = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2RGB
        )

        mp_image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=rgb_frame
        )


        # ====================================================
        # HAND DETECTION
        # ====================================================

        result = landmarker.detect_for_video(
            mp_image,
            frame_timestamp
        )

        frame_timestamp += 33


        fingertip_x = None
        fingertip_y = None

        pinch_active = False

        hovered_tile = None


        # ====================================================
        # HAND FOUND
        # ====================================================

        if result.hand_landmarks:

            hand = result.hand_landmarks[0]

            # Index finger
            index_tip = hand[8]

            # Thumb
            thumb_tip = hand[4]


            # ------------------------------------------------
            # CAMERA COORDINATES
            # ------------------------------------------------

            fingertip_x = int(
                index_tip.x * camera_width
            )

            fingertip_y = int(
                index_tip.y * camera_height
            )


            # ------------------------------------------------
            # DRAW FINGER ON CAMERA
            # ------------------------------------------------

            camera_finger_x = int(
                fingertip_x
                * CAMERA_WIDTH
                / camera_width
            )

            camera_finger_y = int(
                fingertip_y
                * CAMERA_HEIGHT
                / camera_height
            )

            cv2.circle(
                camera_display,

                (
                    camera_finger_x,
                    camera_finger_y
                ),

                8,

                (0, 255, 0),

                -1
            )


            # ------------------------------------------------
            # PINCH DETECTION
            # ------------------------------------------------

            pinch_distance = distance_between_points(
                thumb_tip,
                index_tip
            )

            if pinch_distance < PINCH_THRESHOLD:

                pinch_active = True


            # =================================================
            # ONLY CONTROL PUZZLE IF GAME IS NOT FINISHED
            # =================================================

            if puzzle_started and not game_finished:

                # ---------------------------------------------
                # MAP CAMERA POSITION TO PUZZLE
                # ---------------------------------------------

                normalized_x = (
                    fingertip_x - capture_x1
                ) / capture_size

                normalized_y = (
                    fingertip_y - capture_y1
                ) / capture_size


                puzzle_x = int(
                    normalized_x * PUZZLE_SIZE
                )

                puzzle_y = int(
                    normalized_y * PUZZLE_SIZE
                )


                # ---------------------------------------------
                # FIND HOVERED TILE
                # ---------------------------------------------

                hovered_tile = get_tile_from_position(
                    puzzle_x,
                    puzzle_y
                )


                # ---------------------------------------------
                # PINCH ACTION
                # ---------------------------------------------

                current_time = time.time()

                if pinch_active:

                    if (
                        current_time
                        - last_pinch_time
                        > PINCH_COOLDOWN
                    ):

                        if hovered_tile is not None:

                            # =================================
                            # FIRST PINCH
                            # =================================

                            if selected_tile is None:

                                selected_tile = hovered_tile

                                message = (
                                    "Selected! "
                                    "Move to another piece."
                                )

                                last_pinch_time = (
                                    current_time
                                )


                            # =================================
                            # SECOND PINCH
                            # =================================

                            else:

                                if (
                                    hovered_tile
                                    != selected_tile
                                ):

                                    # Swap pieces
                                    tiles[
                                        selected_tile
                                    ], tiles[
                                        hovered_tile
                                    ] = (
                                        tiles[
                                            hovered_tile
                                        ],

                                        tiles[
                                            selected_tile
                                        ]
                                    )

                                    message = (
                                        "Pieces swapped!"
                                    )

                                else:

                                    message = (
                                        "Same piece selected."
                                    )


                                selected_tile = None

                                last_pinch_time = (
                                    current_time
                                )


                                # =================================
                                # CHECK SOLVED IMMEDIATELY
                                # =================================

                                if is_solved(
                                    tiles,
                                    original_tiles
                                ):

                                    game_finished = True

                                    message = (
                                        "PUZZLE SOLVED!"
                                    )

                                    selected_tile = None


        # ====================================================
        # CREATE PUZZLE CANVAS
        # ====================================================

        puzzle_canvas = np.zeros(
            (
                PUZZLE_SIZE,
                PUZZLE_SIZE,
                3
            ),
            dtype=np.uint8
        )


        # ====================================================
        # DRAW PUZZLE
        # ====================================================

        if puzzle_started:

            draw_puzzle(
                puzzle_canvas,
                tiles
            )


            # -----------------------------------------------
            # HOVERED TILE
            # -----------------------------------------------

            if (
                hovered_tile is not None
                and not game_finished
            ):

                tile_size = (
                    PUZZLE_SIZE
                    // GRID_SIZE
                )

                row = (
                    hovered_tile
                    // GRID_SIZE
                )

                col = (
                    hovered_tile
                    % GRID_SIZE
                )

                x1 = col * tile_size
                y1 = row * tile_size

                x2 = x1 + tile_size
                y2 = y1 + tile_size

                cv2.rectangle(
                    puzzle_canvas,

                    (x1, y1),

                    (x2, y2),

                    (0, 255, 255),

                    5
                )


            # -----------------------------------------------
            # SELECTED TILE
            # -----------------------------------------------

            if selected_tile is not None:

                tile_size = (
                    PUZZLE_SIZE
                    // GRID_SIZE
                )

                row = (
                    selected_tile
                    // GRID_SIZE
                )

                col = (
                    selected_tile
                    % GRID_SIZE
                )

                x1 = col * tile_size
                y1 = row * tile_size

                x2 = x1 + tile_size
                y2 = y1 + tile_size

                cv2.rectangle(
                    puzzle_canvas,

                    (x1, y1),

                    (x2, y2),

                    (0, 255, 0),

                    7
                )


        else:

            cv2.putText(
                puzzle_canvas,

                "PRESS C TO CAPTURE",

                (
                    120,
                    PUZZLE_SIZE // 2
                ),

                cv2.FONT_HERSHEY_SIMPLEX,

                1.5,

                (255, 255, 255),

                3
            )


        # ====================================================
        # REFERENCE IMAGE
        # ====================================================

        reference_width = 180
        reference_height = 180

        if captured_image is not None:

            reference = cv2.resize(
                captured_image,
                (
                    reference_width,
                    reference_height
                )
            )

        else:

            reference = np.zeros(
                (
                    reference_height,
                    reference_width,
                    3
                ),
                dtype=np.uint8
            )


        # ====================================================
        # COMPLETE WINDOW
        # ====================================================

        window_width = (
            PUZZLE_SIZE
            + CAMERA_WIDTH
            + 40
        )

        # Extra room for status and buttons
        window_height = PUZZLE_SIZE + 130

        window = np.zeros(
            (
                window_height,
                window_width,
                3
            ),
            dtype=np.uint8
        )


        # ====================================================
        # PUT PUZZLE
        # ====================================================

        window[
            0:PUZZLE_SIZE,
            0:PUZZLE_SIZE
        ] = puzzle_canvas


        # ====================================================
        # PUT CAMERA
        # ====================================================

        camera_x = PUZZLE_SIZE + 20
        camera_y = 20

        window[
            camera_y:
            camera_y + CAMERA_HEIGHT,

            camera_x:
            camera_x + CAMERA_WIDTH
        ] = camera_display


        # Camera title
        cv2.putText(
            window,

            "CAMERA",

            (
                camera_x,
                camera_y + CAMERA_HEIGHT + 30
            ),

            cv2.FONT_HERSHEY_SIMPLEX,

            0.8,

            (255, 255, 255),

            2
        )


        # ====================================================
        # REFERENCE IMAGE
        # ====================================================

        reference_x = PUZZLE_SIZE + 20

        reference_y = (
            camera_y
            + CAMERA_HEIGHT
            + 55
        )


        window[
            reference_y:
            reference_y + reference_height,

            reference_x:
            reference_x + reference_width
        ] = reference


        cv2.rectangle(
            window,

            (
                reference_x,
                reference_y
            ),

            (
                reference_x + reference_width,
                reference_y + reference_height
            ),

            (255, 255, 255),

            2
        )


        cv2.putText(
            window,

            "ORIGINAL",

            (
                reference_x,
                reference_y + reference_height + 25
            ),

            cv2.FONT_HERSHEY_SIMPLEX,

            0.7,

            (255, 255, 255),

            2
        )


        # ====================================================
        # INSTRUCTIONS
        # ====================================================

        instruction_x = PUZZLE_SIZE + 220

        instruction_y = (
            camera_y
            + CAMERA_HEIGHT
            + 75
        )


        cv2.putText(
            window,

            "C = Capture",

            (
                instruction_x,
                instruction_y
            ),

            cv2.FONT_HERSHEY_SIMPLEX,

            0.65,

            (255, 255, 255),

            2
        )


        cv2.putText(
            window,

            "R = Restart",

            (
                instruction_x,
                instruction_y + 35
            ),

            cv2.FONT_HERSHEY_SIMPLEX,

            0.65,

            (255, 255, 255),

            2
        )


        cv2.putText(
            window,

            "Pinch = Select / Swap",

            (
                instruction_x,
                instruction_y + 70
            ),

            cv2.FONT_HERSHEY_SIMPLEX,

            0.65,

            (255, 255, 255),

            2
        )


        cv2.putText(
            window,

            "Q = Quit",

            (
                instruction_x,
                instruction_y + 105
            ),

            cv2.FONT_HERSHEY_SIMPLEX,

            0.65,

            (255, 255, 255),

            2
        )


        # ====================================================
        # STATUS
        # ====================================================

        if game_finished:

            # Big success message
            cv2.putText(
                window,

                "PUZZLE SOLVED!",

                (
                    20,
                    PUZZLE_SIZE + 45
                ),

                cv2.FONT_HERSHEY_SIMPLEX,

                1.0,

                (0, 255, 0),

                3
            )

            cv2.putText(
                window,

                "R = Restart    Q = Quit",

                (
                    20,
                    PUZZLE_SIZE + 90
                ),

                cv2.FONT_HERSHEY_SIMPLEX,

                0.8,

                (255, 255, 255),

                2
            )

        else:

            cv2.putText(
                window,

                message,

                (
                    20,
                    PUZZLE_SIZE + 45
                ),

                cv2.FONT_HERSHEY_SIMPLEX,

                0.8,

                (0, 255, 255),

                2
            )

            cv2.putText(
                window,

                "R = Restart    Q = Quit",

                (
                    20,
                    PUZZLE_SIZE + 90
                ),

                cv2.FONT_HERSHEY_SIMPLEX,

                0.8,

                (255, 255, 255),

                2
            )


        # ====================================================
        # SHOW WINDOW
        # ====================================================

        cv2.imshow(
            "Hand Gesture Puzzle",
            window
        )


        # ====================================================
        # KEYBOARD CONTROLS
        # ====================================================

        key = cv2.waitKey(1) & 0xFF


        # ====================================================
        # Q = QUIT
        # ====================================================

        if key == ord("q"):

            break


        # ====================================================
        # C = CAPTURE
        # ====================================================

        if key == ord("c"):

            captured_image = frame[
                capture_y1:capture_y2,
                capture_x1:capture_x2
            ].copy()


            captured_image = cv2.resize(
                captured_image,
                (
                    PUZZLE_SIZE,
                    PUZZLE_SIZE
                )
            )


            # Create original pieces
            original_tiles = create_tiles(
                captured_image
            )


            # Create shuffled puzzle
            tiles = shuffle_tiles(
                original_tiles
            )


            puzzle_started = True

            selected_tile = None

            game_finished = False

            last_pinch_time = time.time()

            message = (
                "Puzzle created! Pinch a piece."
            )


        # ====================================================
        # R = RESTART
        # ====================================================

        if key == ord("r"):

            if original_tiles is not None:

                tiles = shuffle_tiles(
                    original_tiles
                )

                selected_tile = None

                game_finished = False

                last_pinch_time = time.time()

                message = (
                    "Puzzle restarted! "
                    "Pinch a piece."
                )


# ============================================================
# CLEANUP
# ============================================================

cap.release()

cv2.destroyAllWindows()