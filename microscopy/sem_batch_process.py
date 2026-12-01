import os
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
import numpy as np

# --- CONFIGURATION ---
INPUT_DIR = Path("./raw_sem_images")
OUTPUT_DIR = Path("./processed_sem_images")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

CROP_BOTTOM_PIXELS = 70 

# What does the scale bar text say in these images?
# We need to tell the script what the physical length of the line represents.
PHYSICAL_SCALE_LENGTH = 1.0  
PHYSICAL_SCALE_UNIT = "µm"

# Style for the new scale bar
SCALE_BAR_HEIGHT = 10    
MARGIN = 20              


def detect_scalebar_pixels(img, bottom_bar_height=70):
    """
    Scans the bottom-left corner of the image to find the width of the white scale bar.
    """
    w, h = img.size
    
    # Crop just the bottom-left corner (x: 0 to 250, y: bottom databar)
    roi = img.crop((0, h - bottom_bar_height, 250, h))
    pixels = np.array(roi)
    
    # Create a true/false grid where True means the pixel is basically pure white
    is_white = pixels > 240
    
    max_width = 0
    # Scan row by row
    for row in is_white:
        current_run = 0
        for pixel in row:
            if pixel:
                current_run += 1
            else:
                if current_run > max_width:
                    max_width = current_run
                current_run = 0
        # Check at the end of the row
        if current_run > max_width:
            max_width = current_run
            
    return max_width


def process_sem_images():
    image_paths = list(INPUT_DIR.glob("*.tif"))
    if not image_paths:
        print("No .tif files found!")
        return

    for path in image_paths:
        img = Image.open(path).convert("L")
        width, height = img.size
        
        # --- 1. AUTO-DETECT PIXEL WIDTH ---
        detected_pixel_width = detect_scalebar_pixels(img, CROP_BOTTOM_PIXELS)
        
        if detected_pixel_width < 10:
            print(f"Skipping {path.name}: Could not detect scale bar.")
            continue
            
        print(f"{path.name}: Detected {detected_pixel_width} px for {PHYSICAL_SCALE_LENGTH} {PHYSICAL_SCALE_UNIT}")
        
        # --- 2. CROP ---
        cropped_height = height - CROP_BOTTOM_PIXELS
        img_cropped = img.crop((0, 0, width, cropped_height))
        
        # --- 3. DRAW NEW SCALE BAR ---
        draw = ImageDraw.Draw(img_cropped)
        
        # Place it in the bottom right
        x1 = width - MARGIN - detected_pixel_width
        y1 = cropped_height - MARGIN - SCALE_BAR_HEIGHT
        x2 = width - MARGIN
        y2 = cropped_height - MARGIN
        
        draw.rectangle([x1, y1, x2, y2], fill="white")
        
        # Add Text
        try:
            font = ImageFont.truetype("arial.ttf", 24) 
            text = f"{PHYSICAL_SCALE_LENGTH} {PHYSICAL_SCALE_UNIT}"
            
            bbox = draw.textbbox((0, 0), text, font=font)
            text_width = bbox[2] - bbox[0]
            
            text_x = x1 + (detected_pixel_width - text_width) / 2
            text_y = y1 - 30 
            draw.text((text_x, text_y), text, fill="white", font=font)
        except OSError:
            pass

        # --- 4. SAVE ---
        out_path = OUTPUT_DIR / f"{path.stem}_clean.tif"
        img_cropped.save(out_path, format="TIFF", compression="tiff_lzw")

if __name__ == "__main__":
    process_sem_images()