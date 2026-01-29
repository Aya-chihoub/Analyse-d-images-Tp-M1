"""
Exercice 1: Mean Filter
Compute a mean filter of size 2k+1.
Pixel values outside of the image domain are supposed to have a zero value.
"""

import cv2
import numpy as np
import matplotlib.pyplot as plt
import argparse
import os


def mean_filter(image: np.ndarray, k: int) -> np.ndarray:
    """
    Compute a mean filter of size 2k+1.
    Pixel values outside of the image domain are supposed to have a zero value.
    """
    height, width = image.shape[:2]
    res = np.zeros_like(image, dtype=np.float32)
    window_size = 2 * k + 1
    total_pixels = window_size * window_size
    
    for i in range(height):
        for j in range(width):
            sum_pixels = 0.0
            for di in range(-k, k + 1):
                for dj in range(-k, k + 1):
                    ni = i + di
                    nj = j + dj
                    if 0 <= ni < height and 0 <= nj < width:
                        sum_pixels += image[ni, nj]
            res[i, j] = sum_pixels / total_pixels
    
    return res


def main():
    parser = argparse.ArgumentParser(description='Apply mean filter to an image')
    parser.add_argument('image', help='Path to input image')
    parser.add_argument('-k', type=int, default=2, help='Filter radius (window size = 2k+1)')
    parser.add_argument('-o', '--output', help='Output path (default: results/mean_filter.png)')
    parser.add_argument('--show', action='store_true', help='Display the result')
    args = parser.parse_args()
    
    # Load image
    img = cv2.imread(args.image, cv2.IMREAD_GRAYSCALE)
    if img is None:
        print(f"Error: Could not load image '{args.image}'")
        return 1
    
    # Apply filter
    result = mean_filter(img, args.k)
    
    # Save result
    os.makedirs('results', exist_ok=True)
    output_path = args.output or 'results/mean_filter.png'
    cv2.imwrite(output_path, result)
    print(f"Result saved to: {output_path}")
    
    # Show if requested
    if args.show:
        plt.figure(figsize=(10, 5))
        plt.subplot(121), plt.imshow(img, cmap='gray'), plt.title('Original')
        plt.subplot(122), plt.imshow(result, cmap='gray'), plt.title(f'Mean Filter (k={args.k})')
        plt.show()
    
    return 0


if __name__ == '__main__':
    exit(main())
