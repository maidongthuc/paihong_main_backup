import cv2
import numpy as np
from skimage.morphology import skeletonize

def process_line(input_path, output_path, threshold=245):
    img = cv2.imread(input_path)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    _, binary = cv2.threshold(
        gray,
        threshold,
        255,
        cv2.THRESH_BINARY_INV
    )
    binary_bool = binary > 0

    skeleton = skeletonize(binary_bool)

    skeleton = np.where(skeleton, 0, 255).astype(np.uint8)

    cv2.imwrite(output_path, skeleton)

if __name__ == "__main__":
    process_line("image_#000000.png", "image_#000000_result.png")