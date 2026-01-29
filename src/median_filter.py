"""
Exercice 5: Median Filter
Compute a median filter of the input float image.
The filter window is a square of (2*size+1)*(2*size+1) pixels.
Values outside image domain are ignored.
"""

import cv2
import numpy as np
import matplotlib.pyplot as plt
import argparse
import os


def median_filter(image: np.ndarray, size: int) -> np.ndarray:
    """
    Compute a median filter of the input float image.
    The filter window is a square of (2*size+1)*(2*size+1) pixels.
    Values outside image domain are ignored.
    The median of a list l of n>2 elements is defined as:
     - l[n/2] if n is odd 
     - (l[n/2-1]+l[n/2])/2 if n is even 
    """
    assert size > 0, "Size must be positive"
    res = image.copy().astype(np.float32)
    
    height, width = image.shape[:2]
    
    for i in range(height):
        for j in range(width):
            window_values = []
            
            for di in range(-size, size + 1):
                for dj in range(-size, size + 1):
                    ni = i + di
                    nj = j + dj
                    
                    if 0 <= ni < height and 0 <= nj < width:
                        window_values.append(image[ni, nj])
            
            if len(window_values) > 0:
                window_values.sort()
                n = len(window_values)
                
                if n % 2 == 1:
                    median_value = window_values[n // 2]
                else:
                    median_value = (window_values[n // 2 - 1] + window_values[n // 2]) / 2.0
                
                res[i, j] = median_value
            else:
                res[i, j] = 0
    
    return res


def main():
    parser = argparse.ArgumentParser(description='Apply median filter to an image')
    parser.add_argument('image', help='Path to input image')
    parser.add_argument('-s', '--size', type=int, default=2, help='Filter radius (window = 2*size+1)')
    parser.add_argument('-o', '--output', help='Output path (default: results/median_filter.png)')
    parser.add_argument('--show', action='store_true', help='Display the result')
    args = parser.parse_args()
    
    # Load image
    img = cv2.imread(args.image, cv2.IMREAD_GRAYSCALE)
    if img is None:
        print(f"Error: Could not load image '{args.image}'")
        return 1
    
    img = img.astype(np.float32)
    
    # Apply median filter
    result = median_filter(img, args.size)
    
    # Save result
    os.makedirs('results', exist_ok=True)
    output_path = args.output or 'results/median_filter.png'
    cv2.imwrite(output_path, result)
    print(f"Result saved to: {output_path}")
    
    # Show if requested
    if args.show:
        plt.figure(figsize=(10, 5))
        plt.subplot(121), plt.imshow(img, cmap='gray'), plt.title('Original')
        plt.subplot(122), plt.imshow(result, cmap='gray'), plt.title(f'Median Filter (size={args.size})')
        plt.show()
    
    return 0


if __name__ == '__main__':
    exit(main())
