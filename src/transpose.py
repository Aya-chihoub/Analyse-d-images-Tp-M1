"""
Exercice 1 (Geometry): Image Transpose
Transpose an image (swap rows and columns).
"""

import cv2
import numpy as np
import matplotlib.pyplot as plt
import argparse
import os


def transpose(image: np.ndarray) -> np.ndarray:
    """Transpose an image (swap rows and columns)."""
    h, w = image.shape[:2]
    res = np.zeros((w, h), dtype=image.dtype)
    
    for i in range(h):
        for j in range(w):
            res[j, i] = image[i, j]
    
    return res


def main():
    parser = argparse.ArgumentParser(description='Transpose an image')
    parser.add_argument('image', help='Path to input image')
    parser.add_argument('-o', '--output', help='Output path (default: results/transpose.png)')
    parser.add_argument('--show', action='store_true', help='Display the result')
    args = parser.parse_args()
    
    # Load image
    img = cv2.imread(args.image, cv2.IMREAD_GRAYSCALE)
    if img is None:
        print(f"Error: Could not load image '{args.image}'")
        return 1
    
    img = img.astype(np.float32)
    
    # Apply transpose
    result = transpose(img)
    
    # Save result
    os.makedirs('results', exist_ok=True)
    output_path = args.output or 'results/transpose.png'
    cv2.imwrite(output_path, result)
    print(f"Result saved to: {output_path}")
    
    # Show if requested
    if args.show:
        plt.figure(figsize=(10, 5))
        plt.subplot(121), plt.imshow(img, cmap='gray'), plt.title('Original')
        plt.subplot(122), plt.imshow(result, cmap='gray'), plt.title('Transposed')
        plt.show()
    
    return 0


if __name__ == '__main__':
    exit(main())
