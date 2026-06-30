import os
import cv2
import numpy as np

# =====================================================
# INPUT AND OUTPUT FOLDERS
# =====================================================

INPUT_FOLDER = "Extracted_Frames"
OUTPUT_FOLDER = "Preprocessed_Frames"

os.makedirs(OUTPUT_FOLDER, exist_ok=True)

# =====================================================
# CLAHE
# =====================================================

clahe = cv2.createCLAHE(
    clipLimit=2.0,
    tileGridSize=(8, 8)
)

# =====================================================
# SUPPORTED IMAGE TYPES
# =====================================================

image_extensions = ('.png', '.jpg', '.jpeg', '.bmp', '.tif', '.tiff')

# =====================================================
# PROCESS EACH SUBFOLDER
# =====================================================

for folder_name in sorted(os.listdir(INPUT_FOLDER)):

    input_subfolder = os.path.join(INPUT_FOLDER, folder_name)

    if not os.path.isdir(input_subfolder):
        continue

    output_subfolder = os.path.join(OUTPUT_FOLDER, folder_name)
    os.makedirs(output_subfolder, exist_ok=True)

    print(f"\nProcessing Folder {folder_name}")

    for filename in sorted(os.listdir(input_subfolder)):

        if not filename.lower().endswith(image_extensions):
            continue

        input_path = os.path.join(input_subfolder, filename)

        image = cv2.imread(input_path, cv2.IMREAD_UNCHANGED)

        if image is None:
            print(f"Cannot read {filename}")
            continue

        # ============================================
        # Convert to grayscale
        # ============================================

        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image.copy()

        # ============================================
        # Denoising
        # ============================================

        denoised = cv2.fastNlMeansDenoising(
            gray,
            None,
            h=5,
            templateWindowSize=7,
            searchWindowSize=21
        )

        # ============================================
        # CLAHE
        # ============================================

        enhanced = clahe.apply(denoised)

        # ============================================
        # Normalize intensity
        # ============================================

        normalized = cv2.normalize(
            enhanced,
            None,
            alpha=0,
            beta=255,
            norm_type=cv2.NORM_MINMAX
        )

        # ============================================
        # Save image
        # ============================================

        output_path = os.path.join(output_subfolder, filename)

        cv2.imwrite(output_path, normalized)

        print(f"Saved -> {folder_name}/{filename}")

print("\n====================================")
print("All folders processed successfully.")
print("====================================")