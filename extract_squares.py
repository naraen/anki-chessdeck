import cv2
import numpy as np
import sys
import os

def detect_board_bounds(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape

    # --- Detect vertical board boundaries ---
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

    if len(transitions_x) < 9:
        raise Exception("Failed to detect vertical board edges")

    board_left = transitions_x[0]
    board_right = transitions_x[8]

    # --- Detect horizontal board boundaries ---
    middle_col = gray[:, w // 2]
    diff_y = np.abs(np.diff(middle_col))
    diff_y = cv2.GaussianBlur(diff_y.astype(np.float32), (1, 15), 0)

    threshold_y = np.mean(diff_y) * 2
    edges_y = np.where(diff_y > threshold_y)[0]

    transitions_y = group_edges(edges_y)

    if len(transitions_y) < 9:
        raise Exception("Failed to detect horizontal board edges")

    board_top = transitions_y[0]
    board_bottom = transitions_y[8]

    return board_left, board_top, board_right, board_bottom


def split_and_save(image_path, output_folder="output_squares"):
    img = cv2.imread(image_path)

    if img is None:
        raise Exception("Could not load image")

    os.makedirs(output_folder, exist_ok=True)

    left, top, right, bottom = detect_board_bounds(img)

    board = img[top:bottom, left:right]

    board_height = bottom - top
    board_width = right - left

    square_h = board_height // 8
    square_w = board_width // 8

    files = ['a','b','c','d','e','f','g','h']

    for row in range(8):
        for col in range(8):
            y1 = row * square_h
            y2 = (row + 1) * square_h
            x1 = col * square_w
            x2 = (col + 1) * square_w

            square = board[y1:y2, x1:x2]

            # Rank 8 at top, rank 1 at bottom
            rank = 8 - row
            file_letter = files[col]

            filename = f"{file_letter}{rank}.png"
            cv2.imwrite(os.path.join(output_folder, filename), square)

    print(f"Saved 64 squares to '{output_folder}' folder.")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python extract_squares.py board.jpg")
        sys.exit(1)

    image_path = sys.argv[1]
    split_and_save(image_path)
