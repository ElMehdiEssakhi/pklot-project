import cv2
import numpy as np
from skimage.feature import hog, local_binary_pattern

# MUST be identical to the values used for training
IMG_SIZE = 64
GRID = 4
LBP_P, LBP_R = 8, 1
N_BINS = LBP_P + 2


def preprocess_array(img_bgr):
    """BGR image (numpy array) -> grayscale 64x64."""
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    return cv2.resize(gray, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_AREA)


def hog_features(gray):
    return hog(gray, orientations=9, pixels_per_cell=(8, 8),
               cells_per_block=(2, 2), block_norm="L2-Hys")


def lbp_features(gray):
    lbp = local_binary_pattern(gray, LBP_P, LBP_R, method="uniform")
    cell = IMG_SIZE // GRID
    hists = []
    for i in range(GRID):
        for j in range(GRID):
            block = lbp[i*cell:(i+1)*cell, j*cell:(j+1)*cell]
            h, _ = np.histogram(block, bins=N_BINS, range=(0, N_BINS))
            hists.append(h / h.sum())
    return np.concatenate(hists)


def extract_from_array(img_bgr):
    """One BGR crop -> one vector of 1924 numbers."""
    gray = preprocess_array(img_bgr)
    return np.concatenate([hog_features(gray), lbp_features(gray)]).astype(np.float32)