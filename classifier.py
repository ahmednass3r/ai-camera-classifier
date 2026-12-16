import os

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter
from sklearn.neighbors import KNeighborsClassifier

# Only this part of the picture is used, as a share of the shorter side.
BOX_SIZE = 0.6
# Distance to the closest saved photo above which an item counts as unknown.
# 0 means the same picture, larger means more different.
MAX_DISTANCE = 0.8
# The item has to fill at least this much of the box.
MIN_ITEM_SIZE = 0.015
# Each photo is also saved slightly turned and resized: (degrees, scale).
VARIATIONS = [(0, 1), (-10, 1), (10, 1), (0, 0.9), (0, 1.1)]
# How much color counts compared with shape.
COLOR_WEIGHT = 0.4

def box_corners(image):
    """Corners of the square in the middle of the picture: left, top, right, bottom."""
    height, width = image.shape[:2]
    side = int(min(height, width) * BOX_SIZE)
    left, top = (width - side) // 2, (height - side) // 2
    return left, top, left + side, top + side


def turn_and_resize(image, degrees, scale):
    height, width = image.shape[:2]
    matrix = cv2.getRotationMatrix2D((width / 2, height / 2), degrees, scale)
    return cv2.warpAffine(image, matrix, (width, height), borderMode=cv2.BORDER_REFLECT)


def edge_directions(gray, cells=8, bins=9):
    """Histogram of edge directions for each cell of a grid (a simple form of HOG)."""
    gray = cv2.GaussianBlur(gray, (5, 5), 0).astype(np.float32)
    strength, angle = cv2.cartToPolar(cv2.Sobel(gray, cv2.CV_32F, 1, 0),
                                      cv2.Sobel(gray, cv2.CV_32F, 0, 1), angleInDegrees=True)
    direction = (angle % 180 * bins / 180).astype(int) % bins
    rows, columns = np.indices(gray.shape)
    cell = rows * cells // gray.shape[0] * cells + columns * cells // gray.shape[1]
    histogram = np.bincount((cell * bins + direction).ravel(), strength.ravel(), cells * cells * bins)
    histogram = np.sqrt(histogram)
    return histogram / (np.linalg.norm(histogram) + 1e-6)


def find_item(image):
    """Return the box and a mask that is high where the item is and low on the background."""
    # Resize the picture so the box is 128 pixels wide, then smooth out camera noise.
    scale = 128 / (min(image.shape[:2]) * BOX_SIZE)
    whole = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    whole = cv2.cvtColor(cv2.GaussianBlur(whole, (5, 5), 0), cv2.COLOR_BGR2LAB)
    left, top, right, bottom = box_corners(whole)

    # What surrounds the box is background. Colors that are rarer there belong to the item.
    bins = np.array([16, 32, 32])
    index = whole.astype(int) * bins // 256
    inside = np.zeros(whole.shape[:2], bool)
    inside[top:bottom, left:right] = True
    item_colors, background = (
        gaussian_filter(np.histogramdd(index[area], bins=bins, range=[(0, b) for b in bins],
                                       density=True)[0], 1)
        for area in (inside, ~inside))
    score = item_colors / (item_colors + 2 * background + 1e-9)

    crop = cv2.resize(whole[top:bottom, left:right], (128, 128))
    score = score[tuple(np.moveaxis(index[top:bottom, left:right], 2, 0))]
    mask = cv2.GaussianBlur(cv2.resize(score.astype(np.float32), (128, 128)), (7, 7), 0)
    return crop, np.clip((mask - 0.45) / 0.35, 0, 1)


def extract_features(image):
    """Describe the color and shape of the item inside the box."""
    crop, mask = find_item(image)

    # Color of the item only, without brightness so lighting matters less.
    color = np.histogram2d(crop[:, :, 1].ravel(), crop[:, :, 2].ravel(), bins=24,
                           range=[[64, 192], [64, 192]], weights=mask.ravel())[0]
    color = cv2.GaussianBlur(color.astype(np.float32), (3, 3), 0).flatten()
    color = np.sqrt(color / (color.sum() + 1e-6))

    # Shape: which way the edges of the item run in each part of the box.
    shape = edge_directions(mask * 255)

    # How much of the box the item fills. An empty box gives almost nothing.
    size = [np.sqrt(mask.mean())]

    return np.concatenate([color * np.sqrt(COLOR_WEIGHT),
                           shape * np.sqrt(1 - COLOR_WEIGHT), size]).astype(np.float32)


class ObjectClassifier:
    def __init__(self, model_path="learned_items.npz"):
        self.model_path = model_path
        self.features = []
        self.labels = []
        self.knn = None
        self.load_model()

    def learn_object(self, images, label):
        """Save photos of an item and train again."""
        for image in images:
            for degrees, scale in VARIATIONS:
                self.features.append(extract_features(turn_and_resize(image, degrees, scale)))
                self.labels.append(label)
        self.train_model()
        self.save_model()

    def train_model(self):
        self.knn = None
        if self.features:
            self.knn = KNeighborsClassifier(n_neighbors=min(5, len(self.features)),
                                            weights="distance")
            self.knn.fit(np.array(self.features), np.array(self.labels))

    def recognize_object(self, image):
        """Return (name, confidence in percent), or (None, 0.0) for an unknown item."""
        if self.knn is None:
            return None, 0.0
        features = [extract_features(image)]
        if features[0][-1] ** 2 < MIN_ITEM_SIZE:
            return None, 0.0
        closest = self.knn.kneighbors(features, n_neighbors=1)[0][0][0]
        if closest > MAX_DISTANCE:
            return None, 0.0
        votes = self.knn.predict_proba(features)[0]
        # High only if the photo is close to a saved one and the neighbors agree.
        confidence = votes.max() * (1 - closest / (2 * MAX_DISTANCE)) * 100
        return str(self.knn.classes_[votes.argmax()]), float(confidence)

    def get_learned_items(self):
        """Return {name: number of photos}."""
        return {label: self.labels.count(label) // len(VARIATIONS) for label in dict.fromkeys(self.labels)}

    def delete_item(self, label):
        kept = [(f, l) for f, l in zip(self.features, self.labels) if l != label]
        self.features = [f for f, _ in kept]
        self.labels = [l for _, l in kept]
        self.train_model()
        self.save_model()

    def save_model(self):
        np.savez(self.model_path, features=np.array(self.features, dtype=np.float32),
                 labels=np.array(self.labels, dtype=str))

    def load_model(self):
        if not os.path.exists(self.model_path):
            return
        try:
            with np.load(self.model_path) as data:
                self.features = list(data["features"])
                self.labels = [str(label) for label in data["labels"]]
            self.train_model()
        except (OSError, ValueError, KeyError) as error:
            print(f"Could not load the saved items: {error}")
            self.features, self.labels = [], []
