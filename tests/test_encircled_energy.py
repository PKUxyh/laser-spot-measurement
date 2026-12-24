import numpy as np

from analysis import calculate_encircled_energy


def test_encircled_energy_counts_all_pixels_in_an_off_center_frame():
    data = np.array([[8, 1, 2, 3], [0, 1, 3, 2], [1, 0, 4, 25]], dtype=float)
    center = (0.25, 0.5)
    pixel_width = 0.4
    radii, percentages = calculate_encircled_energy(data, center, pixel_width)

    y, x = np.indices(data.shape)
    distances = pixel_width * np.hypot(x - center[0], y - center[1])
    expected = [100 * data[distances <= radius + 1e-12].sum() / data.sum()
                for radius in radii]
    np.testing.assert_allclose(percentages, expected)
    np.testing.assert_allclose(radii[-1], distances.max())
    assert percentages[0] == 0
    assert percentages[-1] == 100


def test_encircled_energy_matches_circular_gaussian_integral():
    y, x = np.indices((401, 401))
    center = (200.25, 200.75)
    sigma = 20
    pixel_width = 0.44
    squared_radius = (x - center[0])**2 + (y - center[1])**2
    data = np.exp(-squared_radius / (2 * sigma**2))

    radii, percentages = calculate_encircled_energy(data, center, pixel_width)
    expected = 100 * (1 - np.exp(-0.5 * (radii / (sigma * pixel_width))**2))
    # Finite pixels near the aperture boundary cause small sampling differences.
    np.testing.assert_allclose(percentages, expected, atol=0.4)
