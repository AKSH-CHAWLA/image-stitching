import cv2
import numpy as np
import matplotlib.pyplot as plt

# =====================================================
# Load Images
# =====================================================

img1 = cv2.imread("Preprocessed_Frames/1/frame_000.png", cv2.IMREAD_GRAYSCALE)
img2 = cv2.imread("Preprocessed_Frames/1/frame_001.png", cv2.IMREAD_GRAYSCALE)

if img1 is None or img2 is None:
    print("Error loading images.")
    exit()

# =====================================================
# SIFT Detector
# =====================================================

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

if des1 is None or des2 is None:
    print("Descriptors not found.")
    exit()

# =====================================================
# BF Matcher
# =====================================================

bf = cv2.BFMatcher(cv2.NORM_L2)

matches = bf.knnMatch(des1, des2, k=2)

# =====================================================
# Lowe Ratio Test
# =====================================================

ratio = 0.85

good_matches = []

for m, n in matches:
    if m.distance < ratio * n.distance:
        good_matches.append(m)

print("Total Matches :", len(matches))
print("Good Matches  :", len(good_matches))

# Need minimum 3 for affine estimation
if len(good_matches) < 3:
    print("Not enough matches.")
    exit()

# =====================================================
# Convert Keypoints
# =====================================================

src_pts = np.float32(
    [kp1[m.queryIdx].pt for m in good_matches]
).reshape(-1,1,2)

dst_pts = np.float32(
    [kp2[m.trainIdx].pt for m in good_matches]
).reshape(-1,1,2)

# =====================================================
# Estimate Affine Transformation using RANSAC
# =====================================================

M, mask = cv2.findHomography(
    src_pts,
    dst_pts,
    cv2.RANSAC,
    3.0
)

if M is None:
    print("Affine estimation failed.")
    exit()

print("\nAffine Transformation Matrix:\n")
print(M)

# =====================================================
# Count Inliers
# =====================================================

matchesMask = inliers.ravel().tolist()

num_inliers = sum(matchesMask)

print("\nRANSAC Inliers :", num_inliers)
print("RANSAC Outliers:", len(matchesMask) - num_inliers)

# =====================================================
# Draw Only Inliers
# =====================================================

draw_params = dict(
    matchColor=(0,255,0),
    singlePointColor=None,
    matchesMask=matchesMask,
    flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS
)

result = cv2.drawMatches(
    img1,
    kp1,
    img2,
    kp2,
    good_matches,
    None,
    **draw_params
)

plt.figure(figsize=(15,7))
plt.imshow(result)
plt.title("RANSAC Inlier Matches")
plt.axis("off")
plt.show()

# =====================================================
# Print Translation
# =====================================================

tx = M[0,2]
ty = M[1,2]

print("\nEstimated Translation")
print("---------------------")
print(f"X Translation : {tx:.2f} pixels")
print(f"Y Translation : {ty:.2f} pixels")