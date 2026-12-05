# Image Processing App

**A pixel-level image toolkit built from scratch.** It stores images as grids of RGB pixels and implements the transforms itself: negation, grayscale, rotation, green-screen compositing, sticker overlays, and a k-nearest-neighbors image classifier.

Built as a mid-quarter project for DSC 20 at UC San Diego.

## What's included

- **`RGBImage`.** The core image class. It holds a 2D grid of RGB pixels and supports size lookup, pixel get and set, and copying.
- **`ImageProcessingTemplate`.** A base class for processors that tracks cost.
- **`StandardImageProcessing`.** Negation, grayscale, and 180-degree rotation, plus a coupon system that affects the cost of later operations.
- **`PremiumImageProcessing`.** Green-screen replacement (`chroma_key`) and sticker overlay at a given position.
- **`ImageKNNClassifier`.** A k-nearest-neighbors classifier for images. It stores labeled examples, measures distance between images, votes among the nearest neighbors, and predicts labels for new images.

## Setup

```bash
pip install numpy pillow
```

## Usage

```python
from midqtr_project import img_read_helper, img_save_helper, StandardImageProcessing

img = img_read_helper("photo.png")
processor = StandardImageProcessing()
result = processor.grayscale(img)
img_save_helper("photo_gray.png", result)
```

## Tech stack

Python, NumPy, Pillow

## Author

Pranav Kumarsubha · [LinkedIn](https://linkedin.com/in/pranav-kumarsubha) · [GitHub](https://github.com/pranavks12345)
