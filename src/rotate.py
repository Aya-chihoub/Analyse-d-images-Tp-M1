"""
Exercice 4 (Geometry): Image Rotation
Rotate an image by a given angle around its center.
"""

import cv2
import numpy as np
import matplotlib.pyplot as plt
import argparse
import os

from interpolation import interpolate_nearest, interpolate_bilinear


def rotate(image: np.ndarray, angle_deg: float, interpolation_func) -> np.ndarray:
    """
    Rotate an image by the given angle (in degrees) around its center.
    Uses the specified interpolation function for sampling.
    """
    h, w = image.shape[:2]
    cy, cx = h / 2.0, w / 2.0
    
    angle_rad = np.deg2rad(angle_deg)
    cos_a = np.cos(angle_rad)
    sin_a = np.sin(angle_rad)
    
    res = np.zeros_like(image, dtype=np.float32)
    
    for i in range(h):
        for j in range(w):
            # Translate to center
            y_centered = i - cy
            x_centered = j - cx
            
            # Inverse rotation (to find source pixel)
            y_src = cos_a * y_centered + sin_a * x_centered + cy
            x_src = -sin_a * y_centered + cos_a * x_centered + cx
            
            # Check bounds and interpolate
            if 0 <= y_src < h and 0 <= x_src < w:
                res[i, j] = interpolation_func(image, y_src, x_src)
            else:
                res[i, j] = 0  # Black for out of bounds
    
    return res


def main():
    parser = argparse.ArgumentParser(description='Rotate an image')
    parser.add_argument('image', help='Path to input image')
    parser.add_argument('-a', '--angle', type=float, default=30, help='Rotation angle in degrees')
    parser.add_argument('-m', '--method', choices=['nearest', 'bilinear'], default='bilinear',
                        help='Interpolation method')
    parser.add_argument('-o', '--output', help='Output path (default: results/rotate.png)')
    parser.add_argument('--show', action='store_true', help='Display the result')
    args = parser.parse_args()
    
    # Load image
    img = cv2.imread(args.image, cv2.IMREAD_GRAYSCALE)
    if img is None:
        print(f"Error: Could not load image '{args.image}'")
        return 1
    
    img = img.astype(np.float32)
    
    # Select interpolation function
    if args.method == 'nearest':
        interp_func = interpolate_nearest
    else:
        interp_func = interpolate_bilinear
    
    # Apply rotation
    result = rotate(img, args.angle, interp_func)
    
    # Save result
    os.makedirs('results', exist_ok=True)
    output_path = args.output or 'results/rotate.png'
    cv2.imwrite(output_path, result)
    print(f"Result saved to: {output_path}")
    
    # Show if requested
    if args.show:
        plt.figure(figsize=(10, 5))
        plt.subplot(121), plt.imshow(img, cmap='gray'), plt.title('Original')
        plt.subplot(122), plt.imshow(result, cmap='gray'), plt.title(f'Rotation {args.angle}° ({args.method})')
        plt.show()
    
    return 0


if __name__ == '__main__':
    exit(main())
