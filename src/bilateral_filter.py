"""
Exercice 4: Bilateral Filter
Performs a bilateral filter with spatial and intensity smoothing.
"""

import cv2
import numpy as np
import matplotlib.pyplot as plt
import argparse
import os


def gaussian(x: float, sigma: float) -> float:
    """1D Gaussian function centered at 0."""
    return np.exp(-(x ** 2) / (2 * sigma ** 2))


def create_gaussian_kernel(size: int, sigma: float) -> np.ndarray:
    """Create a normalized Gaussian kernel."""
    kernel = np.zeros((size, size))
    center = size // 2
    for i in range(size):
        for j in range(size):
            x, y = i - center, j - center
            kernel[i, j] = np.exp(-(x**2 + y**2) / (2 * sigma**2))
    return kernel / kernel.sum()


def bilateral_filter(image: np.ndarray, kernel: np.ndarray, sigma_r: float) -> np.ndarray:
    """
    Performs a bilateral filter with the given spatial smoothing kernel 
    and an intensity smoothing of scale sigma_r.
    """
    img_height, img_width = image.shape[:2]
    kernel_height, kernel_width = kernel.shape
    k_center_y = kernel_height // 2
    k_center_x = kernel_width // 2
    
    image_float = image.astype(np.float32)
    res = np.zeros_like(image, dtype=np.float32)
    
    for i in range(img_height):
        for j in range(img_width):
            center_value = image_float[i, j]
            weighted_sum = 0.0
            weight_sum = 0.0
            
            for ki in range(kernel_height):
                for kj in range(kernel_width):
                    # Don't flip kernel for bilateral - just iterate neighborhood
                    ni = i + (ki - k_center_y)
                    nj = j + (kj - k_center_x)
                    
                    if 0 <= ni < img_height and 0 <= nj < img_width:
                        neighbor_value = image_float[ni, nj]
                        spatial_weight = kernel[ki, kj]
                        intensity_diff = neighbor_value - center_value
                        range_weight = gaussian(intensity_diff, sigma_r)
                        combined_weight = spatial_weight * range_weight
                        
                        weighted_sum += combined_weight * neighbor_value
                        weight_sum += combined_weight
            
            if weight_sum > 0:
                res[i, j] = weighted_sum / weight_sum
            else:
                res[i, j] = center_value
    
    return res


def main():
    parser = argparse.ArgumentParser(description='Apply bilateral filter to an image')
    parser.add_argument('image', help='Path to input image')
    parser.add_argument('--kernel-size', type=int, default=5, help='Spatial kernel size')
    parser.add_argument('--sigma-spatial', type=float, default=1.5, help='Spatial sigma')
    parser.add_argument('--sigma-range', type=float, default=50.0, help='Intensity range sigma')
    parser.add_argument('-o', '--output', help='Output path (default: results/bilateral_filter.png)')
    parser.add_argument('--show', action='store_true', help='Display the result')
    args = parser.parse_args()
    
    # Load image
    img = cv2.imread(args.image, cv2.IMREAD_GRAYSCALE)
    if img is None:
        print(f"Error: Could not load image '{args.image}'")
        return 1
    
    img = img.astype(np.float32)
    
    # Create spatial kernel and apply bilateral filter
    spatial_kernel = create_gaussian_kernel(args.kernel_size, args.sigma_spatial)
    result = bilateral_filter(img, spatial_kernel, args.sigma_range)
    
    # Save result
    os.makedirs('results', exist_ok=True)
    output_path = args.output or 'results/bilateral_filter.png'
    cv2.imwrite(output_path, result)
    print(f"Result saved to: {output_path}")
    
    # Show if requested
    if args.show:
        plt.figure(figsize=(10, 5))
        plt.subplot(121), plt.imshow(img, cmap='gray'), plt.title('Original')
        plt.subplot(122), plt.imshow(result, cmap='gray'), plt.title('Bilateral Filter')
        plt.show()
    
    return 0


if __name__ == '__main__':
    exit(main())
