import cv2
import matplotlib.pyplot as plt

# Original image
original = cv2.imread("Extracted_Frames/1/frame_000.png", cv2.IMREAD_GRAYSCALE)

# Preprocessed image
processed = cv2.imread("Preprocessed_Frames/1/frame_000.png", cv2.IMREAD_GRAYSCALE)

# Create SIFT detector
sift = cv2.SIFT_create()

# Detect keypoints
kp1, des1 = sift.detectAndCompute(original, None)
kp2, des2 = sift.detectAndCompute(processed, None)

print("Original Keypoints :", len(kp1))
print("Processed Keypoints:", len(kp2))

img1 = cv2.drawKeypoints(
    original,
    kp1,
    None,
    flags=cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS
)

img2 = cv2.drawKeypoints(
    processed,
    kp2,
    None,
    flags=cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS
)

plt.figure(figsize=(10,5))

plt.subplot(1,2,1)
plt.imshow(img1, cmap='gray')
plt.title(f'Original ({len(kp1)} keypoints)')
plt.axis('off')

plt.subplot(1,2,2)
plt.imshow(img2, cmap='gray')
plt.title(f'Processed ({len(kp2)} keypoints)')
plt.axis('off')

plt.show()