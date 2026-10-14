"""Monte Carlo images of an axisymmetric disk, computed with numba.

The disk is a set of concentric thin annuli, each with its own face-on surface
brightness and a Gaussian vertical distribution. Random points are drawn in
each annulus, rotated to the viewing inclination and binned into pixels. All
lengths are in pixels.

The method follows RAVE (Han & Wyatt, https://github.com/yinuohan/Rave), with
these differences:
  * radii are drawn directly from the exact annulus density (r dr),
  * weighted points are accumulated straight into the final image, so no
    (n_rings, dim, dim) array of ring images is stored,
  * annuli with zero weight are skipped,
  * the total flux of each annulus is exact (RAVE truncates the number of
    points per annulus to an integer, biasing the innermost annuli low).
"""
import numpy as np
from numba import njit


@njit(cache=True)
def _accumulate(image, r_bounds, weights, heights, cos_i, sin_i, dim, npp, seed):
    np.random.seed(seed)
    half = 0.5 * dim   # image centre in pixel units (a pixel corner if dim is even)
    for k in range(len(weights)):
        w = weights[k]
        if w == 0.0:
            continue
        r0sq = r_bounds[k] ** 2
        dr_sq = r_bounds[k + 1] ** 2 - r0sq
        area = np.pi * dr_sq
        n = max(1, int(area * npp))
        w_pt = w * area / n   # face-on, each pixel of area 1 receives w on average
        h = heights[k]
        for _ in range(n):
            r = np.sqrt(r0sq + np.random.random() * dr_sq)
            theta = 2.0 * np.pi * np.random.random()
            x = r * np.cos(theta)
            y = r * np.sin(theta)
            z = np.random.normal(0.0, h) if h > 0 else 0.0
            ix = int(np.floor(x + half))
            iy = int(np.floor(cos_i * y - sin_i * z + half))
            if 0 <= ix < dim and 0 <= iy < dim:
                image[iy, ix] += w_pt


def max_visible_radius(dim, inclination, scale_height, n_sigma=4.0):
    """Largest annulus radius (pixels) that can put points inside the image.

    An annulus at radius r viewed at inclination i projects to an ellipse with
    semi-axes r and r*cos(i), smeared vertically by n_sigma * scale_height * r *
    sin(i). Annuli beyond the returned radius cannot reach the field of view, so
    need not be rendered. Face-on this is the half-diagonal; for inclined disks
    it is larger, and infinite when the vertical smearing alone spans the image.

    Args:
        dim (int): Image size in pixels (square).
        inclination (float): Inclination in degrees.
        scale_height (float): Vertical standard deviation relative to radius.
        n_sigma (float): Extent of the Gaussian tail treated as visible.

    Returns:
        float: Radius in pixels (may be ``inf``).
    """
    inc = np.deg2rad(inclination)
    a = np.cos(inc)
    b = n_sigma * scale_height * np.sin(inc)
    if a <= b:
        return np.inf
    h = 0.5 * dim
    # Solves a*sqrt(r^2 - h^2) - b*r = h (image edge at x = h, the best case for reaching it)
    return h * (b + np.sqrt(b * b + (a * a - b * b) * (1 + a * a))) / (a * a - b * b)


def render_annuli(r_bounds, weights, heights, inclination, dim,
                  n_points_per_pixel=10, seed=None):
    """Make an image of concentric Gaussian-thickness annuli by Monte Carlo.

    Args:
        r_bounds (array): Annulus boundaries (pixels), length n_rings + 1.
        weights (array): Face-on surface brightness of each annulus, length n_rings.
        heights (array or float): Standard deviation of the vertical Gaussian of
            each annulus (pixels).
        inclination (float): Inclination in degrees (0 = face-on, 90 = edge-on).
        dim (int): Image size in pixels (square).
        n_points_per_pixel (float): Points per pixel for a face-on view. Noise
            in the image decreases as 1/sqrt of this.
        seed (int, optional): Random seed. If None, one is drawn from NumPy's
            global generator, so ``np.random.seed`` makes the result reproducible.

    Returns:
        np.ndarray: (dim, dim) image, same units as ``weights``. The disk's
        major axis runs along the x axis (columns).
    """
    r_bounds = np.asarray(r_bounds, dtype=float)
    weights = np.asarray(weights, dtype=float)
    heights = np.broadcast_to(np.asarray(heights, dtype=float), weights.shape)
    if r_bounds.size != weights.size + 1:
        raise ValueError("r_bounds must have one more element than weights")
    if seed is None:
        seed = np.random.randint(0, 2**31 - 1)
    seed = int(seed) % 2**32   # numba seeds with a uint32
    inc = np.deg2rad(inclination)
    image = np.zeros((dim, dim))
    _accumulate(image, r_bounds, weights, np.ascontiguousarray(heights),
                np.cos(inc), np.sin(inc), dim, float(n_points_per_pixel), seed)
    return image
