# AI Camera Classifier

A desktop app that learns to recognize objects from your webcam. You show it an item, take a few photos, give it a name, and it can recognize that item the next time it sees it.

I built it with Python, OpenCV, scikit-learn and Tkinter.

## What it does

- Learns new items from photos you take in the app
- Recognizes them live on the webcam and shows how confident it is
- Says "Unknown item" when nothing it knows is close enough
- Lists the items it has learned and lets you delete them

## How it works

Only the box in the middle of the picture is used. The app compares the colors inside the box with the colors around it to work out which part is the item and which part is the background.

It then describes the item by its colors and the direction of its edges. To recognize something, it looks for the closest saved photos using k-nearest neighbors. If even the closest one is too different, the item is unknown.

The items are saved in `learned_items.npz` on your computer. Photos are not saved, only the numbers that describe them.

## Running it

You need Python 3.10 or newer and a webcam.

1. Download the project and install the packages:

   ```
   git clone https://github.com/ahmednass3r/ai-camera-classifier.git
   cd ai-camera-classifier
   pip install -r requirements.txt
   ```

2. Start the app:

   ```
   python main.py
   ```

3. In "Learn New Items", start the camera and hold an item inside the box. Take about 10 photos, turning and moving the item a little each time, then save it with a name.

4. Do the same for a few more items.

5. Open "Recognize Items", start recognition, and show it one of your items.

It works best when the item has different colors from the background and there is enough light.

## Tests

For privacy, the tests use drawn pictures instead of real photos. They also don't need a webcam:

```
pip install pytest
python -m pytest
```
