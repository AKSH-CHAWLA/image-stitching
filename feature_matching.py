import cv2
import matplotlib.pyplot as plt

# -------------------------------------------------
# Load two adjacent images
# -------------------------------------------------

img1 = cv2.imread("Preprocessed_Frames/1/frame_000.png", cv2.IMREAD_GRAYSCALE)
img2 = cv2.imread("Preprocessed_Frames/1/frame_001.png", cv2.IMREAD_GRAYSCALE)

# -------------------------------------------------
# Create SIFT detector
# -------------------------------------------------

sift = cv2.SIFT_create(
    nfeatures=500,
    contrastThreshold=0.01,
    edgeThreshold=5,
    sigma=1.2
)

kp1, des1 = sift.detectAndCompute(img1, None)
kp2, des2 = sift.detectAndCompute(img2, None)

print(f"Image 1 Keypoints : {len(kp1)}")
print(f"Image 2 Keypoints : {len(kp2)}")

# -------------------------------------------------
# BF Matcher
# -------------------------------------------------

bf = cv2.BFMatcher(cv2.NORM_L2)

matches = bf.knnMatch(des1, des2, k=2)

# -------------------------------------------------
# Lowe Ratio Test
# -------------------------------------------------

good_matches = []

ratio = 0.85

for m, n in matches:
    if m.distance < ratio * n.distance:
        good_matches.append(m)

print("Total Matches :", len(matches))
print("Good Matches  :", len(good_matches))

# -------------------------------------------------
# Draw Matches
# -------------------------------------------------

matched_image = cv2.drawMatches(
    img1,
    kp1,
    img2,
    kp2,
    good_matches,
    None,
    flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS
)

plt.figure(figsize=(14,6))
plt.imshow(matched_image, cmap='gray')
plt.title(f"Good Matches = {len(good_matches)}")
plt.axis("off")
plt.show()