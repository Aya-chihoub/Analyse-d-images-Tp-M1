"""
Exercice 3: Sobel Edge Detection
Compute the sum of absolute partial derivatives according to Sobel's method.
"""

import cv2
import numpy as np
import matplotlib.pyplot as plt
import argparse
import os

from convolution import convolution


def edge_sobel(image: np.ndarray) -> np.ndarray:
    """
    Compute the sum of absolute partial derivatives according to Sobel's method.
    """
    sobel_x = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=np.float32)
    sobel_y = np.array([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=np.float32)
    
    gradient_x = convolution(image.astype(np.float32), sobel_x)
    gradient_y = convolution(image.astype(np.float32), sobel_y)
    
    return np.abs(gradient_x) + np.abs(gradient_y)


def main():
    parser = argparse.ArgumentParser(description='Apply Sobel edge detection to an image')
    parser.add_argument('image', help='Path to input image')
    parser.add_argument('-o', '--output', help='Output path (default: results/edge_sobel.png)')
    parser.add_argument('--show', action='store_true', help='Display the result')
    args = parser.parse_args()
    
    # Load image
    img = cv2.imread(args.image, cv2.IMREAD_GRAYSCALE)
    if img is None:
        print(f"Error: Could not load image '{args.image}'")
        return 1
    
    img = img.astype(np.float32)
    
    # Apply Sobel edge detection
    result = edge_sobel(img)
    
    # Save result
    os.makedirs('results', exist_ok=True)
    output_path = args.output or 'results/edge_sobel.png'
    cv2.imwrite(output_path, result)
    print(f"Result saved to: {output_path}")
    
    # Show if requested
    if args.show:
        plt.figure(figsize=(10, 5))
        plt.subplot(121), plt.imshow(img, cmap='gray'), plt.title('Original')
        plt.subplot(122), plt.imshow(result, cmap='gray'), plt.title('Sobel Edge Detection')
        plt.show()
    
    return 0


if __name__ == '__main__':
    exit(main())
