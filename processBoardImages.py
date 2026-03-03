import csv
import base64
import re
import os
import cv2
import numpy as np
from skimage.metrics import structural_similarity as ssim

# ==========================
# CONFIGURATION
# ==========================
INPUT_FILE = "data/chessAnkiExport.txt"
OUTPUT_FILE = "data/chessAnkiExport_updated.txt"
IMAGE_OUTPUT_DIR = "boards"
DATASET_FOLDER = "dataset"

BOARD_TOTAL_SIZE = 390
BOARD_BORDER_WIDTH = 15
BOARD_INNER_SIZE = BOARD_TOTAL_SIZE - 2 * BOARD_BORDER_WIDTH
BOARD_CELL_SIZE = BOARD_INNER_SIZE // 8

#const headers = 'Id,Question,FEN,Answer,Image'.split(',');
IMAGE_COLUMN_INDEX = 4      # column containing base64 image
QUESTION_COLUMN_INDEX = 1       # column containing "#523:" and white/black
FEN_COLUMN_INDEX = 2    # column to update with function return value
ANSWER_COLUMN_INDEX = 3  # column containing the answer (not used in processing, but may be needed for output)
HEADER_ROWS = 4

# Mapping Unicode chess symbols → PGN letters
CHESS_MAP = str.maketrans({
    "♔": "K", "♚": "K",
    "♕": "Q", "♛": "Q",
    "♖": "R", "♜": "R",
    "♗": "B", "♝": "B",
    "♘": "N", "♞": "N",
    "♙": "",  "♟": "",   # pawns usually omitted in PGN
})
# ==========================

def load_templates():
    templates = {}

    for label in os.listdir(DATASET_FOLDER):
        label_path = os.path.join(DATASET_FOLDER, label)
        if not os.path.isdir(label_path):
            continue

        templates[label] = []

        for file in os.listdir(label_path):
            if file.lower().endswith((".png", ".jpg", ".jpeg")):
                img = cv2.imread(os.path.join(label_path, file))
                gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
                templates[label].append(gray)

    print(f"Loaded templates for {len(templates)} classes.")
    return templates


# ==============================
# DETECT BOARD BOUNDS
# ==============================

def detect_board_bounds(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape

    middle_row = gray[h // 2, :]
    diff_x = np.abs(np.diff(middle_row))
    diff_x = cv2.GaussianBlur(diff_x.astype(np.float32), (15, 1), 0)
    threshold_x = np.mean(diff_x) * 2
    edges_x = np.where(diff_x > threshold_x)[0]

    def group_edges(edges, gap=10):
        groups = []
        current = [edges[0]]
        for e in edges[1:]:
            if e - current[-1] < gap:
                current.append(e)
            else:
                groups.append(current)
                current = [e]
        groups.append(current)
        return [int(np.mean(g)) for g in groups]

    transitions_x = group_edges(edges_x)
    board_left = transitions_x[0]
    board_right = transitions_x[8]

    middle_col = gray[:, w // 2]
    diff_y = np.abs(np.diff(middle_col))
    diff_y = cv2.GaussianBlur(diff_y.astype(np.float32), (1, 15), 0)
    threshold_y = np.mean(diff_y) * 2
    edges_y = np.where(diff_y > threshold_y)[0]
    transitions_y = group_edges(edges_y)
    board_top = transitions_y[0]
    board_bottom = transitions_y[8]

    return board_left, board_top, board_right, board_bottom


# ==============================
# CLASSIFY SQUARE
# ==============================

def classify_square(square, templates):
    square_gray = cv2.cvtColor(square, cv2.COLOR_BGR2GRAY)

    best_score = -1
    best_label = None

    for label, template_list in templates.items():
        for template in template_list:
            resized = cv2.resize(square_gray, (template.shape[1], template.shape[0]))
            score = ssim(resized, template)

            if score > best_score:
                best_score = score
                best_label = label

    return best_label


# ============================================================
# REPLACE UNICODE CHARACTERS WITH EQUIVALENT PGN STANDARD
# ============================================================
def normalize_pgn_line(line: str) -> str:
    return line.translate(CHESS_MAP)

# ==============================
# BUILD FEN
# ==============================
def label_to_fen_symbol(label):
    mapping = {
        "wP": "P", "wN": "N", "wB": "B", "wR": "R", "wQ": "Q", "wK": "K",
        "bP": "p", "bN": "n", "bB": "b", "bR": "r", "bQ": "q", "bK": "k",
        "empty": None
    }
    return mapping.get(label)


def build_fen(labels, player_turn):
    fen = ""

    for row in range(8):
        empty_count = 0

        for col in range(8):
            label = labels[row * 8 + col]
            symbol = label_to_fen_symbol(label)

            if symbol is None:
                empty_count += 1
            else:
                if empty_count > 0:
                    fen += str(empty_count)
                    empty_count = 0
                fen += symbol

        if empty_count > 0:
            fen += str(empty_count)

        if row < 7:
            fen += "/"

    return fen + f" {player_turn} - - 0 1"


# ==============================
# PROCESS ONE BOARD
# ==============================

def process_board(image_path, player_turn):
    img = cv2.imread(image_path)

    left, top, right, bottom = detect_board_bounds(img)
    board = img[top:bottom, left:right]

    square_h = (bottom - top) // 8
    square_w = (right - left) // 8

    labels = []

    for row in range(8):
        for col in range(8):
            y1 = row * square_h
            y2 = (row + 1) * square_h
            x1 = col * square_w
            x2 = (col + 1) * square_w

            square = board[y1:y2, x1:x2]
            label = classify_square(square, templates)
            labels.append(label)

    return build_fen(labels, player_turn)


# ==============================
# DETECT IMAGE TYPE USING MAGIC BYTES
# ==============================
def detect_image_type(image_bytes):
    if image_bytes.startswith(b'\xff\xd8\xff'):
        return "jpg"
    elif image_bytes.startswith(b'\x89PNG\r\n\x1a\n'):
        return "png"
    else:
        return "jpg"  # fallback


# ==============================
# FLIP BOARD IF ORIENTATION BLACK
# ==============================
def flip_board_with_border(img: np.ndarray, border_width: int = 15) -> np.ndarray:
    """
    Flips a square chessboard image so black is at the bottom.
    The image must include borders with rank/file labels aligned with the cells.
    Board cells and border “pieces” are flipped consistently.
    
    Parameters:
        img: np.ndarray
            Input image including borders
        border_width: int
            Width of the border in pixels
    
    Returns:
        np.ndarray: flipped image
    """
    total_size = img.shape[0]
    assert img.shape[0] == img.shape[1], "Image must be square"
    
    board_size = total_size - 2 * border_width
    cell_size = board_size // 8
    
    # Coordinates of the inner board
    top = border_width
    bottom = border_width + board_size
    left = border_width
    right = border_width + board_size
    
    # --------------------------
    # Flip inner board cells
    # --------------------------
    inner_board = img[top:bottom, left:right]
    
    # Helper to flip 8x8 board cells
    def flip_board_cells_only(board_img):
        cells = [[
            board_img[r*cell_size:(r+1)*cell_size, c*cell_size:(c+1)*cell_size]
            for c in range(8)]
            for r in range(8)
        ]
        flipped_cells = cells[::-1]           # flip rows
        flipped_cells = [row[::-1] for row in flipped_cells]  # flip columns
        new_img = np.zeros_like(board_img)
        for r in range(8):
            for c in range(8):
                new_img[r*cell_size:(r+1)*cell_size, c*cell_size:(c+1)*cell_size] = flipped_cells[r][c]
        return new_img
    
    flipped_board = flip_board_cells_only(inner_board)
    
    # --------------------------
    # Flip border “cells” using same logic
    # --------------------------
    # Top border
    top_border = img[0:border_width, left:right]
    top_cells = [top_border[:, i*cell_size:(i+1)*cell_size] for i in range(8)]
    top_border_flipped = np.hstack(top_cells[::-1])
    
    # Bottom border
    bottom_border = img[bottom:, left:right]
    bottom_cells = [bottom_border[:, i*cell_size:(i+1)*cell_size] for i in range(8)]
    bottom_border_flipped = np.hstack(bottom_cells[::-1])
    
    # Left border
    left_border = img[top:bottom, 0:border_width]
    left_cells = [left_border[i*cell_size:(i+1)*cell_size, :] for i in range(8)]
    left_border_flipped = np.vstack(left_cells[::-1])
    
    # Right border
    right_border = img[top:bottom, right:]
    right_cells = [right_border[i*cell_size:(i+1)*cell_size, :] for i in range(8)]
    right_border_flipped = np.vstack(right_cells[::-1])
    
    # --------------------------
    # Reassemble full image
    # --------------------------
    result_img = img.copy()
    result_img[top:bottom, left:right] = flipped_board
    result_img[0:border_width, left:right] = top_border_flipped
    result_img[bottom:, left:right] = bottom_border_flipped
    result_img[top:bottom, 0:border_width] = left_border_flipped
    result_img[top:bottom, right:] = right_border_flipped
    
    return result_img

# ==============================
# MAIN PROGRAM EXECUTION
# ==============================

templates = load_templates()

os.makedirs(IMAGE_OUTPUT_DIR, exist_ok=True)

puzzle_pattern = re.compile(r"#(\d+):")
base64_pattern = re.compile(r'data:image/jpeg;base64,([^"]+)')

with open(INPUT_FILE, "r", newline="", encoding="utf-8") as infile, \
     open(OUTPUT_FILE, "w", newline="", encoding="utf-8") as outfile:

    reader = csv.reader(infile, delimiter="\t")
    writer = csv.writer(outfile, delimiter="\t")

    # ==========================
    # COPY HEADER ROWS
    # ==========================
    for _ in range(HEADER_ROWS):
        header_row = next(reader, None)
        if header_row:
            writer.writerow(header_row)

    # ==========================
    # PROCESS DATA ROWS
    # ==========================
    for row in reader:
        try:
            image_field = row[IMAGE_COLUMN_INDEX]
            text_field = row[QUESTION_COLUMN_INDEX]

            # Extract puzzle number
            puzzle_match = puzzle_pattern.search(text_field)
            if not puzzle_match:
                writer.writerow(row)
                continue

            puzzle_number = puzzle_match.group(1)

            # Determine white or black
            lower_text = text_field.lower()
            if "white" in lower_text:
                color_suffix = "w"
            elif "black" in lower_text:
                color_suffix = "b"
            else:
                writer.writerow(row)
                continue

            # Extract base64 image data
            base64_match = base64_pattern.search(image_field)
            if not base64_match:
                writer.writerow(row)
                continue

            base64_data = base64_match.group(1)
            image_bytes = base64.b64decode(base64_data)
            ext = detect_image_type(image_bytes)

            image_filename = f"ChessPolgar_{puzzle_number}_{color_suffix}.{ext}"
            image_path = os.path.join(IMAGE_OUTPUT_DIR, image_filename)

            #rotate image if black to move
            image_array = np.frombuffer(image_bytes, dtype=np.uint8)

            # Decode into OpenCV image
            img = cv2.imdecode(image_array, cv2.IMREAD_COLOR)

            if img is None:
                raise ValueError("Image decode failed")

            # Rotate 180 degrees (if black to move)
            #if color_suffix == "b":
            #    img = flip_board_with_border(img, border_width=BOARD_BORDER_WIDTH)

            # Save image
            cv2.imwrite(image_path, img)

            # Replace image column with normal img tag
            row[IMAGE_COLUMN_INDEX] = f'<img src="{image_filename}">'

            # Update FEN column
            fen_text = process_board(image_path, color_suffix)
            #if color_suffix == "b":
            #    fen_text = fen_text[::-1]
                
            # Ensure row has enough columns
            if FEN_COLUMN_INDEX >= len(row):
                row.extend([""] * (FEN_COLUMN_INDEX - len(row) + 1))

            row[FEN_COLUMN_INDEX] = fen_text

            # Cleanup Unicode chess symbols in answer column
            pgn_text = normalize_pgn_line(row[ANSWER_COLUMN_INDEX])
            row[ANSWER_COLUMN_INDEX] = pgn_text

        except Exception as e:
            print(f"Error processing row: {e}")

        writer.writerow(row)

print("Done!")