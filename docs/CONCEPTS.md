# Concepts behind the project

![The five transformations](images/transforms.png)

Grey is the poster before, blue is after. DoF (degrees of freedom) is how many numbers you may choose freely.

## 1. Homogeneous coordinates

A 2x2 matrix can rotate and scale, but it cannot translate, because it always sends (0, 0) to (0, 0). The fix is to write the point (x, y) as (x, y, 1) and use a 3x3 matrix. Every transformation below is then one matrix, and several can be multiplied into one.

After multiplying you get (X, Y, w). Divide by w to get back to pixels: (X/w, Y/w).

## 2. The basic transformations

All examples move the point (2, 1).

**Translation** by (3, 1):

```
[1 0 3] [2]   [5]
[0 1 1] [1] = [2]
[0 0 1] [1]   [1]
```

**Scaling** by 2 in x and 3 in y:

```
[2 0 0] [2]   [4]
[0 3 0] [1] = [3]
[0 0 1] [1]   [1]
```

**Rotation** by angle t, here 90 degrees (cos = 0, sin = 1):

```
[cos t  -sin t  0] [2]   [-1]
[sin t   cos t  0] [1] = [ 2]
[0       0      1] [1]   [ 1]
```

In images y points down, so this matrix turns things clockwise on screen. `cv2.getRotationMatrix2D` uses the opposite sign: a positive angle there is counter-clockwise.

**Order matters.** The matrix nearest the point acts first.

- Rotate 90, then translate (3, 1): (2, 1) -> (-1, 2) -> **(2, 3)**
- Translate (3, 1), then rotate 90: (2, 1) -> (5, 2) -> **(-2, 5)**

To rotate about a point c instead of the origin: move c to the origin, rotate, move back, `T(c) R T(-c)`.

## 3. Affine transformation

```
[a b c]
[d e f]
[0 0 1]
```

Six free numbers: any mix of translation, rotation, scaling and shear. Three point pairs fix it, since each pair gives two equations. In OpenCV: `getAffineTransform` and `warpAffine` (2x3 matrix).

The last row is (0, 0, 1), so w is always 1 and there is no real division. **Parallel lines therefore stay parallel.** A photo of a wall taken from an angle breaks that rule, because the far edge looks shorter. So an affine map can match three marker corners but misses the fourth.

On the demo photo the miss is 5.8 px at the fourth marker corner. At the poster corners, five times further out, it is 26 to 40 px.

## 4. Homography (projective transformation)

```
[a b c]        u = (ax + by + c) / (gx + hy + 1)
[d e f]        v = (dx + ey + f) / (gx + hy + 1)
[g h 1]
```

Now w depends on where the point is, and that division creates perspective. Take g = 0.01 and leave the rest as the identity, applied to a 100 x 100 square:

| Point | w = 0.01x + 1 | Result |
|---|---|---|
| (0, 0) | 1 | (0, 0) |
| (100, 0) | 2 | (50, 0) |
| (100, 100) | 2 | (50, 50) |
| (0, 100) | 1 | (0, 100) |

The left edge is still 100 long and the right edge is now 50. It looks further away.

**Why four points?** The matrix has nine numbers, but multiplying all of them by the same factor changes nothing, so eight are free. Each point pair gives two equations, so four pairs are needed, with no three on one line. For one pair (x, y) -> (u, v):

```
ax + by + c - gxu - hyu = u
dx + ey + f - gxv - hyv = v
```

`cv2.getPerspectiveTransform` solves this 8x8 system for exactly four pairs. `cv2.findHomography` takes four or more, finds the best fit, and can ignore wrong pairs with RANSAC.

**Where it comes from.** A camera maps a 3D point with `K [r1 r2 r3 t]`. On a flat wall Z = 0, so r3 drops out and a 3x3 matrix is left: `H = K [r1 r2 t]`. That is why one homography describes a flat wall exactly, and why it fails for anything not flat. `synthetic.camera_homography` builds the test photo this way.

**Horizon.** Where w = 0 the point goes to infinity. Past that line w changes sign and the result is nonsense. A very large poster at a steep angle can reach it, so `crosses_horizon` checks.

## 5. warpPerspective

`getPerspectiveTransform` only gives the matrix. `warpPerspective` moves the pixels, and it works **backwards**: for every output pixel it uses the inverse matrix to ask which poster position lands there. Going forwards would leave holes where the poster gets stretched. The position is usually between pixels, so it mixes the four neighbours (bilinear interpolation).

`perspectiveTransform` is a different function: it moves a list of points, not an image.

## 6. ArUco markers

A marker is a black square with a grid of black and white cells inside. `DICT_6X6_250` means 6 x 6 cells and 250 different ids. Detection:

1. Threshold the grey image and find outlines with four corners.
2. Undo the perspective of each candidate, using a homography.
3. Read the cells as bits and look the pattern up in the dictionary. A few wrong bits can be corrected.
4. Return the id and the corners, always starting from the marker's own top-left. This is how a rotated marker still gives an upright poster.

The marker needs a white border, otherwise step 1 cannot see its edge.

**Corner accuracy.** A small error at the marker grows on a poster five times its size. On the demo photo, turning on `CORNER_REFINE_SUBPIX` cut the worst poster-corner error from 9.1 px to 1.7 px.

## 7. Scale and offset in this project

The poster is not enlarged by 5. Instead a small window on the poster is matched to the marker, and the rest of the poster follows with the same homography.

For a 640 x 360 poster and scale 5, the window side is 640 / 5 = 128 px. One marker width on the wall is 128 poster pixels, so the poster is 640/128 = 5 markers wide and 360/128 = 2.81 markers high.

**The mistake in the first version.** It used a window of 640/5 by 360/5 = 128 x 72 px. Matching a 128 x 72 rectangle to a square marker stretches the height, so every poster came out 5 x 5 markers, square, whatever its real shape. For a square poster you would never notice.

An offset moves the window. Moving the window left on the poster moves the poster right on the wall, which is why the code subtracts it.

## 8. Mask and blending

`warpPerspective` returns a full-size image that is black outside the poster. The mask says which pixels belong to the poster.

- First version: a polygon mask that is 0 or 255, combined with `bitwise_and` and `add`. It works, but the edge is jagged.
- Now: a white image is warped with the same matrix. Edge pixels come out grey, meaning partly covered, and are used as weights: `poster + wall * (1 - alpha)`.

## 9. Questions to test yourself

1. Why can a 2x2 matrix not translate?
2. How many point pairs does an affine transformation need, and how many does a homography need? Why?
3. Which entries of a homography create perspective?
4. What is the difference between `getPerspectiveTransform`, `perspectiveTransform` and `warpPerspective`?
5. Why does `warpPerspective` use the inverse matrix?
6. When would you use `findHomography` instead of `getPerspectiveTransform`?
7. A poster is 400 x 800 px and the scale is 4. How large is the window, and how many markers high is the poster? *(100 px, 8 markers)*
8. Why does the method fail on a round column?
9. To place a 3D cube on the marker, what would you need besides the homography? *(Camera calibration K, then `solvePnP` for R and t.)*
