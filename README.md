# TP3 - Image Analysis

## Project Structure

```
TP/
├── src/                    # Source modules (functions)
│   ├── mean_filter.py      # Exercice 1: Mean filter
│   ├── convolution.py      # Exercice 2: Convolution
│   ├── edge_sobel.py       # Exercice 3: Sobel edge detection
│   ├── bilateral_filter.py # Exercice 4: Bilateral filter
│   ├── median_filter.py    # Exercice 5: Median filter
│   ├── transpose.py        # Geometry Ex 1: Image transpose
│   ├── interpolation.py    # Geometry Ex 2-3: Interpolation & expansion
│   └── rotate.py           # Geometry Ex 4: Rotation
├── originals/              # Original input images
├── results/                # Output images
├── COMPTE_RENDU_TP3_Aya_CHIHOUB_M1_VMI.pdf    # compte rendu
└── README.md               # This file
```

## Command Line Usage

Each module can be run from the command line with any image:

### Filtering Functions

```bash
# Mean filter
python src/mean_filter.py <image> [-k RADIUS] [--show]
python src/mean_filter.py camera.png -k 2 --show

# Convolution (Gaussian)
python src/convolution.py <image> [--show]
python src/convolution.py camera.png --show

# Sobel edge detection
python src/edge_sobel.py <image> [--show]
python src/edge_sobel.py camera.png --show

# Bilateral filter
python src/bilateral_filter.py <image> [--kernel-size N] [--sigma-spatial F] [--sigma-range F] [--show]
python src/bilateral_filter.py camera.png --sigma-range 50 --show

# Median filter
python src/median_filter.py <image> [-s SIZE] [--show]
python src/median_filter.py camera.png -s 2 --show
```

### Geometry Functions

```bash
# Transpose
python src/transpose.py <image> [--show]
python src/transpose.py cat.jpg --show

# Expand (interpolation)
python src/interpolation.py <image> [-f FACTOR] [-m nearest|bilinear] [--show]
python src/interpolation.py cat.jpg -f 3 -m bilinear --show

# Rotate
python src/rotate.py <image> [-a ANGLE] [-m nearest|bilinear] [--show]
python src/rotate.py cat.jpg -a 30 -m bilinear --show
```

### Common Options

- `-o, --output PATH`: Specify output file path (default: results/<filter_name>.png)
- `--show`: Display the result with matplotlib

## Examples

```bash
# Apply mean filter with radius 3 and display result
python src/mean_filter.py originals/camera.png -k 3 --show

# Apply Sobel edge detection and save to custom path
python src/edge_sobel.py originals/camera.png -o results/my_edges.png

# Rotate image by 45 degrees using bilinear interpolation
python src/rotate.py originals/cat.jpg -a 45 -m bilinear --show
```

## Requirements

- Python 3.x
- numpy
- opencv-python (cv2)
- matplotlib
