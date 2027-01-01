# Rotating Calipers Minimum Bounding Box

An efficient, dependency-free Python implementation of **Andrew's Monotone Chain** convex hull algorithm and **Rotating Calipers** to compute the exact minimum-area oriented bounding box (OBB) and maximum polygon diameter (antipodal pairs) in 2D space.

## Background

Oriented Bounding Boxes (OBBs) are essential in robotics, computer vision, GIS, collision detection, and packing optimization. Unlike axis-aligned bounding boxes (AABBs), OBBs fit the orientation of arbitrary 2D point clouds tightly.

1. **Convex Hull (Andrew's Monotone Chain)**: Finds the boundary vertices in $\mathcal{O}(N \log N)$ time.
2. **Rotating Calipers**: Rotates bounding caliper supports around the convex polygon in linear $\mathcal{O}(H)$ time to find the minimum bounding area and antipodal diameter without exhaustive pair checking.

## Features

- Pure Python standard library (no NumPy or external dependencies required).
- Andrew's Monotone Chain algorithm for robust CCW 2D convex hull generation.
- Exact linear-time rotating calipers for:
  - Minimum-area oriented bounding box (width, height, area, center, orientation angle, corners).
  - Polygon diameter (maximum pairwise point distance).
- Clean self-contained verification demo.

## Usage

Run directly with Python 3:

```bash
python main.py
```

## Example Output

```text
=== Rotating Calipers: Minimum Bounding Box & Polygon Diameter ===

Sample Point Cloud: 154 points generated.
Convex Hull Vertices: 14 points (CCW traversal).

--- Ground Truth vs Estimated Bounding Box ---
Dimension:  Ground Truth = 12.00 x 5.00 | Estimated = 12.0 x 5.0
Area:       Ground Truth = 60.00        | Estimated = 60.0
Center:     Ground Truth = (10.00, 15.00)    | Estimated = (10.0, 15.0)
Angle:      Ground Truth = 35.0°          | Estimated = 35.0°

--- Caliper Polygon Diameter ---
Theoretical Max Diagonal: 13.0000
Estimated Hull Diameter:  13.0000 between (3.633, 10.545) and (16.367, 19.455)

--- Recovered Bounding Box Corners ---
  Corner 0: (7.953, 6.069)
  Corner 1: (17.783, 12.951)
  Corner 2: (12.047, 23.931)
  Corner 3: (2.217, 17.049)
```
