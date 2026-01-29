"""
Exercice 2: Convolution
Compute the convolution of a float image by kernel.
Result has the same size as image.
Pixel values outside of the image domain are supposed to have a zero value.
"""

import cv2
import numpy as np
import matplotlib.pyplot as plt
import argparse
import os


def convolution(image: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    """
    Compute the convolution of a float image by kernel.
    Result has the same size as image.
    Pixel values outside of the image domain are supposed to have a zero value.
    """
    res = image.copy().astype(np.float32)
    
    img_height, img_width = image.shape[:2]
    kernel_height, kernel_width = kernel.shape
    
    k_center_y = kernel_height // 2
    k_center_x = kernel_width // 2
    
    for i in range(img_height):
        for j in range(img_width):
            sum_val = 0.0
            
            for ki in range(kernel_height):
                for kj in range(kernel_width):
                    # In convolution, we flip the kernel
                    ni = i - (ki - k_center_y)
                    nj = j - (kj - k_center_x)
                    
                    if 0 <= ni < img_height and 0 <= nj < img_width:
                        sum_val += image[ni, nj] * kernel[ki, kj]
            
            res[i, j] = sum_val
    
    return res


def gaussian_kernel(size: int = 5) -> np.ndarray:
    """Return a normalized Gaussian 5x5 kernel."""
    kernel = np.array([
        [1,  4,  7,  4, 1],
        [4, 16, 26, 16, 4],
        [7, 26, 41, 26, 7],
        [4, 16, 26, 16, 4],
        [1,  4,  7,  4, 1]
    ], dtype=np.float32) / 273
    return kernel


def main():
    parser = argparse.ArgumentParser(description='Apply convolution to an image')
    parser.add_argument('image', help='Path to input image')
    parser.add_argument('-o', '--output', help='Output path (default: results/convolution.png)')
    parser.add_argument('--show', action='store_true', help='Display the result')
    args = parser.parse_args()
    
    # Load image
    img = cv2.imread(args.image, cv2.IMREAD_GRAYSCALE)
    if img is None:
        print(f"Error: Could not load image '{args.image}'")
        return 1
    
    img = img.astype(np.float32)
    
    # Apply Gaussian convolution
    kernel = gaussian_kernel()
    result = convolution(img, kernel)
    
    # Save result
    os.makedirs('results', exist_ok=True)
    output_path = args.output or 'results/convolution.png'
    cv2.imwrite(output_path, result)
    print(f"Result saved to: {output_path}")
    
    # Show if requested
    if args.show:
        plt.figure(figsize=(10, 5))
        plt.subplot(121), plt.imshow(img, cmap='gray'), plt.title('Original')
        plt.subplot(122), plt.imshow(result, cmap='gray'), plt.title('Convolution (Gaussian 5x5)')
        plt.show()
    
    return 0


if __name__ == '__main__':
    exit(main())
