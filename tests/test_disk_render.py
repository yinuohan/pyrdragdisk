import numpy as np
import astropy.units as u
import pytest
import pyrdragdisk as pyr
from pyrdragdisk.disk_render import render_annuli, max_visible_radius


def _setup(n, scale_height=0.05):
    r_bounds = np.arange(0, n + 1)
    mids = (r_bounds[1:] + r_bounds[:-1]) / 2
    weights = np.exp(-0.5 * ((mids - 0.6 * n) / (0.15 * n)) ** 2)
    return r_bounds, weights, scale_height * mids, 2 * n


def test_face_on_flux_and_reproducibility():
    r_bounds, weights, heights, dim = _setup(40)
    img = render_annuli(r_bounds, weights, heights, 0, dim, 10, seed=3)
    # face-on flux = sum of weight * annulus area (all within the image)
    expected = np.sum(weights * np.pi * (r_bounds[1:] ** 2 - r_bounds[:-1] ** 2))
    assert img.sum() == pytest.approx(expected, rel=1e-3)
    assert np.array_equal(img, render_annuli(r_bounds, weights, heights, 0, dim, 10, seed=3))


def test_edge_on_is_thin():
    r_bounds, weights, heights, dim = _setup(40, scale_height=0.0)
    img = render_annuli(r_bounds, weights, heights, 90, dim, 10, seed=1)
    rows = np.flatnonzero(img.sum(1))
    assert list(rows) == [dim // 2]          # flux only in the row at y = 0
    # and it is symmetric about the centre
    assert img[dim // 2, :dim // 2].sum() == pytest.approx(img[dim // 2, dim // 2:].sum(), rel=0.05)


@pytest.mark.parametrize("dim", [80, 81])
def test_centred_for_even_and_odd_dim(dim):
    r_bounds = np.arange(0, 31)
    weights = np.ones(30)
    img = render_annuli(r_bounds, weights, 0.0, 0, dim, 300, seed=2)
    yy, xx = np.indices(img.shape)
    c = (dim - 1) / 2   # centre of the array in pixel-index coordinates
    assert (img * xx).sum() / img.sum() == pytest.approx(c, abs=0.15)
    assert (img * yy).sum() / img.sum() == pytest.approx(c, abs=0.15)


@pytest.mark.parametrize("inc", [0, 60, 80, 89])
def test_bins_beyond_max_visible_radius_do_not_contribute(inc):
    dim, sh = 60, 0.05
    n_all = 6 * dim
    r_vis = max_visible_radius(dim, inc, sh)
    n_cap = int(min(n_all, np.ceil(r_vis)))
    def img(n):
        rb = np.arange(n + 1); mids = (rb[1:] + rb[:-1]) / 2
        return render_annuli(rb, np.ones(n), sh * mids, inc, dim, 10, seed=5)
    full, capped = img(n_all), img(n_cap)
    assert capped.sum() == pytest.approx(full.sum(), rel=2e-3)


def test_seed_is_wrapped_for_numba():
    r_bounds, weights, heights, dim = _setup(10)
    a = render_annuli(r_bounds, weights, heights, 30, dim, 5, seed=-1)
    b = render_annuli(r_bounds, weights, heights, 30, dim, 5, seed=2**32 - 1)
    assert np.array_equal(a, b)


def test_matches_rave():
    rave = pytest.importorskip("rave")
    r_bounds, weights, heights, dim = _setup(40)
    inc, n_img = 60, 6
    ref = render_annuli(r_bounds, weights, heights, inc, dim, 400, seed=100)
    R = np.array([rave.MakeImage(r_bounds, weights, heights, inc, dim, 10, None,
                                 rapid=False, verbose=False).image for _ in range(n_img)])
    F = np.array([render_annuli(r_bounds, weights, heights, inc, dim, 10, seed=s)
                  for s in range(n_img)])
    assert F.sum((1, 2)).mean() == pytest.approx(R.sum((1, 2)).mean(), rel=5e-3)
    assert F.std(0).mean() == pytest.approx(R.std(0).mean(), rel=0.1)
    rms = lambda a: np.sqrt(np.mean((a - ref) ** 2))
    assert rms(F[0]) == pytest.approx(rms(R[0]), rel=0.15)


def test_image_from_profile_runs_and_caps_bins():
    r = np.linspace(1, 400, 400)
    S = np.exp(-0.5 * ((r - 200) / 40) ** 2) * u.Jy / u.sr
    img = pyr.Image.from_disk_surface_brightness_profile(
        S, r, dist_pc=10, scale_height=0.05, inclination=60, position_angle=30,
        pixel_scale=1 * u.au, fov=400 * u.au, seed=0)
    assert img.data.shape == (400, 400)
    assert img.data.unit == u.Jy / u.sr
    assert img.data.value.sum() > 0


def test_deprecated_points_per_pixel_alias():
    r = np.linspace(1, 100, 100)
    S = np.exp(-0.5 * ((r - 50) / 10) ** 2) * u.Jy / u.sr
    kw = dict(S_r=S, r_au=r, dist_pc=10, scale_height=0.05, resolution=100, seed=0)
    new = pyr.Image.from_disk_surface_brightness_profile(**kw, n_points_per_pixel=5)
    with pytest.warns(DeprecationWarning):
        old = pyr.Image.from_disk_surface_brightness_profile(**kw, rave_points_per_pixel=5)
    assert np.array_equal(new.data.value, old.data.value)


def test_blank_profile_gives_blank_image_with_warning():
    r = np.linspace(1, 100, 50)
    S = np.zeros_like(r) * u.Jy / u.sr
    with pytest.warns(pyr.PyrDragDiskWarning):
        img = pyr.Image.from_disk_surface_brightness_profile(
            S, r, dist_pc=10, scale_height=0.05, resolution=64)
    assert img.data.shape == (64, 64)
    assert not img.data.value.any()


def test_extent_matches_requested_pixel_scale():
    r = np.linspace(1, 100, 50)
    S = np.ones_like(r) * u.Jy / u.sr
    img = pyr.Image.from_disk_surface_brightness_profile(
        S, r, dist_pc=10, scale_height=0.05, pixel_scale=2 * u.au, fov=200 * u.au, seed=0)
    assert img.data.shape == (100, 100)
    assert img.pixel_scale.to_value(u.arcsec) == pytest.approx(2 / 10)
    assert img.extent[1] == pytest.approx(100 / 10)   # half the fov in arcsec
