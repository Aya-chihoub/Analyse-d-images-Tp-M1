"""
Exercice 2 & 3 (Geometry): Image Interpolation and Expansion
Nearest neighbor and bilinear interpolation for image expansion.
"""

import cv2
import numpy as np
import matplotlib.pyplot as plt
import argparse
import os


def interpolate_nearest(image: np.ndarray, y: float, x: float) -> float:
    """
    Nearest neighbor interpolation.
    Returns the value of the nearest pixel.
    """
    h, w = image.shape[:2]
    yi = int(round(y))
    xi = int(round(x))
    
    yi = max(0, min(yi, h - 1))
    xi = max(0, min(xi, w - 1))
    
    return float(image[yi, xi])


def interpolate_bilinear(image: np.ndarray, y: float, x: float) -> float:
    """
    Bilinear interpolation.
    Interpolates between the 4 surrounding pixels.
    """
    h, w = image.shape[:2]
    
    x0 = int(np.floor(x))
    y0 = int(np.floor(y))
    x1 = x0 + 1
    y1 = y0 + 1
    
    x0 = max(0, min(x0, w - 1))
    x1 = max(0, min(x1, w - 1))
    y0 = max(0, min(y0, h - 1))
    y1 = max(0, min(y1, h - 1))
    
    dx = x - int(np.floor(x))
    dy = y - int(np.floor(y))
    
    f11 = image[y0, x0]
    f21 = image[y0, x1]
    f12 = image[y1, x0]
    f22 = image[y1, x1]
    
    v = (1 - dx) * (1 - dy) * f11 + dx * (1 - dy) * f21 + (1 - dx) * dy * f12 + dx * dy * f22
    return float(v)


def expand(image: np.ndarray, factor: int, interpolation_func) -> np.ndarray:
    """
    Expand an image by the given factor using the specified interpolation function.
    """
    h, w = image.shape[:2]
    out_h = h * factor
    out_w = w * factor
    res = np.zeros((out_h, out_w), dtype=np.float32)
    
    for oy in range(out_h):
        # Map output coordinate to input coordinate
        y = oy / float(factor)
        for ox in range(out_w):
            x = ox / float(factor)
            res[oy, ox] = interpolation_func(image, y, x)
    
    return res


def main():
    parser = argparse.ArgumentParser(description='Expand an image using interpolation')
    parser.add_argument('image', help='Path to input image')
    parser.add_argument('-f', '--factor', type=int, default=3, help='Expansion factor')
    parser.add_argument('-m', '--method', choices=['nearest', 'bilinear'], default='bilinear',
                        help='Interpolation method')
    parser.add_argument('-o', '--output', help='Output path (default: results/expand_<method>.png)')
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
    
    # Apply expansion
    result = expand(img, args.factor, interp_func)
    
    # Save result
    os.makedirs('results', exist_ok=True)
    output_path = args.output or f'results/expand_{args.method}.png'
    cv2.imwrite(output_path, result)
    print(f"Result saved to: {output_path}")
    
    # Show if requested
    if args.show:
        method_name = 'Nearest Neighbor' if args.method == 'nearest' else 'Bilinear'
        plt.figure(figsize=(12, 5))
        # Use interpolation='nearest' to show actual pixels without matplotlib smoothing
        plt.subplot(121), plt.imshow(img, cmap='gray', interpolation='nearest'), plt.title(f'Original {img.shape}')
        plt.subplot(122), plt.imshow(result, cmap='gray', interpolation='nearest'), plt.title(f'{method_name} x{args.factor}')
        plt.suptitle(f'Image size: {img.shape} -> {result.shape}')
        plt.show()
    
    return 0


if __name__ == '__main__':
    exit(main())
