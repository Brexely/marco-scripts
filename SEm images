import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import os

# =========================
# USER SETTINGS
# =========================

input_folder = "input_images"
output_folder = "output_images"

# Scale bar settings
pixel_size_nm = 5   # nm per pixel (CHANGE THIS)
scale_bar_length_nm = 500  # desired scale bar length
bar_height_px = 10
margin_px = 20

# Stack output
stack_images = True

# =========================
# FUNCTIONS
# =========================

def crop_black_borders(img, threshold=10):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    _, thresh = cv2.threshold(gray, threshold, 255, cv2.THRESH_BINARY)

    coords = cv2.findNonZero(thresh)
    x, y, w, h = cv2.boundingRect(coords)

    return img[y:y+h, x:x+w]


def add_scale_bar(img):
    h, w, _ = img.shape

    # Convert nm → pixels
    bar_length_px = int(scale_bar_length_nm / pixel_size_nm)

    # Position (bottom left)
    x_start = margin_px
    y_start = h - margin_px

    x_end = x_start + bar_length_px
    y_end = y_start - bar_height_px

    # Draw rectangle (white)
    cv2.rectangle(img, (x_start, y_end), (x_end, y_start), (255, 255, 255), -1)

    # Add text
    text = f"{scale_bar_length_nm} nm"
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.6
    thickness = 2

    (text_w, text_h), _ = cv2.getTextSize(text, font, font_scale, thickness)

    text_x = x_start
    text_y = y_end - 10

    cv2.putText(img, text, (text_x, text_y),
                font, font_scale, (255, 255, 255), thickness, cv2.LINE_AA)

    return img


def process_image(path):
    img = cv2.imread(path)

    cropped = crop_black_borders(img)
    final = add_scale_bar(cropped)

    return final


# =========================
# MAIN
# =========================

os.makedirs(output_folder, exist_ok=True)

processed_images = []

for file in sorted(os.listdir(input_folder)):
    if file.lower().endswith(".tif") or file.lower().endswith(".tiff"):
        path = os.path.join(input_folder, file)

        img = process_image(path)

        out_path = os.path.join(output_folder, f"processed_{file}")
        cv2.imwrite(out_path, img)

        processed_images.append(img)

# =========================
# STACK INTO COLUMN
# =========================

if stack_images and len(processed_images) > 0:
    widths = [img.shape[1] for img in processed_images]
    max_width = max(widths)

    resized = []
    for img in processed_images:
        h, w = img.shape[:2]
        scale = max_width / w
        new_h = int(h * scale)
        resized_img = cv2.resize(img, (max_width, new_h))
        resized.append(resized_img)

    stacked = np.vstack(resized)

    cv2.imwrite(os.path.join(output_folder, "stacked_column.tif"), stacked)

print("Done.")