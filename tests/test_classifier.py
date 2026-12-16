import os
import sys

import cv2
import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from classifier import ObjectClassifier


def picture(draw=None, wall=(180, 190, 200), move=0):
    """A fake webcam picture: a plain wall with an optional item in the middle."""
    rng = np.random.default_rng(move + 100)
    image = np.full((480, 640, 3), wall, np.uint8)
    if draw:
        draw(image, move)
    noise = rng.normal(0, 4, image.shape)
    return np.clip(image + noise, 0, 255).astype(np.uint8)


def ball(image, move):
    cv2.circle(image, (320 + move, 240), 90, (40, 140, 240), -1)


def book(image, move):
    cv2.rectangle(image, (240 + move, 140), (400 + move, 340), (90, 130, 60), -1)


def pen(image, move):
    cv2.rectangle(image, (305 + move, 130), (335 + move, 350), (180, 60, 170), -1)


@pytest.fixture
def classifier(tmp_path):
    classifier = ObjectClassifier(str(tmp_path / "items.npz"))
    classifier.learn_object([picture(ball, move=m) for m in (-10, 0, 10)], "ball")
    classifier.learn_object([picture(book, move=m) for m in (-10, 0, 10)], "book")
    return classifier


def test_learned_items_are_recognized(classifier):
    assert classifier.recognize_object(picture(ball, move=5))[0] == "ball"
    assert classifier.recognize_object(picture(book, move=5))[0] == "book"


def test_a_different_background_still_works(classifier):
    assert classifier.recognize_object(picture(ball, wall=(60, 60, 60), move=5))[0] == "ball"


def test_unknown_items_and_an_empty_box_are_refused(classifier):
    assert classifier.recognize_object(picture(pen)) == (None, 0.0)
    assert classifier.recognize_object(picture()) == (None, 0.0)


def test_items_are_saved_and_deleted(classifier):
    again = ObjectClassifier(classifier.model_path)
    assert again.get_learned_items() == {"ball": 3, "book": 3}
    again.delete_item("ball")
    assert ObjectClassifier(classifier.model_path).get_learned_items() == {"book": 3}
    again.delete_item("book")
    assert again.recognize_object(picture(book)) == (None, 0.0)


def test_nothing_learned_yet(tmp_path):
    empty = ObjectClassifier(str(tmp_path / "items.npz"))
    assert empty.recognize_object(picture(ball)) == (None, 0.0)
