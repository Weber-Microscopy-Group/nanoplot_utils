import math
from types import SimpleNamespace

import polars as pl
import pytest
from nanoplot_utils.jpk import imshow, with_absolute_coordinates


def default_scan(theta):
    grid = SimpleNamespace(
        theta=theta,
        x0=10.0,
        y0=20.0,
        u_length=30.0,
        v_length=2.0,
        i_length=4,
        j_length=3,
    )
    img = SimpleNamespace(
        metadata=SimpleNamespace(grid=grid),
        data=pl.DataFrame({
            "i": [
                0,
                1,
                2,
                3,
                0,
                1,
                2,
                3,
                0,
                1,
                2,
                3,
            ],
            "j": [
                0,
                0,
                0,
                0,
                1,
                1,
                1,
                1,
                2,
                2,
                2,
                2,
            ],
        }),
    )
    return img


def test_absolute_coordinates_rotate_i_and_j_axes():
    scan = default_scan(0)
    coordinates = with_absolute_coordinates(scan)
    assert coordinates["x"].to_list() == pytest.approx([
        10.0,
        20.0,
        30.0,
        40.0,
        10.0,
        20.0,
        30.0,
        40.0,
        10.0,
        20.0,
        30.0,
        40.0,
    ])
    assert coordinates["y"].to_list() == pytest.approx([
        20.0,
        20.0,
        20.0,
        20.0,
        21.0,
        21.0,
        21.0,
        21.0,
        22.0,
        22.0,
        22.0,
        22.0,
    ])

    scan = default_scan(math.pi)
    coordinates = with_absolute_coordinates(scan)
    assert coordinates["x"].to_list() == pytest.approx([
        10.0,
        0.0,
        -10.0,
        -20.0,
        10.0,
        0.0,
        -10.0,
        -20.0,
        10.0,
        0.0,
        -10.0,
        -20.0,
    ])
    assert coordinates["y"].to_list() == pytest.approx([
        20.0,
        20.0,
        20.0,
        20.0,
        19.0,
        19.0,
        19.0,
        19.0,
        18.0,
        18.0,
        18.0,
        18.0,
    ])

    scan = default_scan(math.pi / 2)
    coordinates = with_absolute_coordinates(scan)
    assert coordinates["x"].to_list() == pytest.approx([
        10.0,
        10.0,
        10.0,
        10.0,
        9.0,
        9.0,
        9.0,
        9.0,
        8.0,
        8.0,
        8.0,
        8.0,
    ])
    assert coordinates["y"].to_list() == pytest.approx([
        20.0,
        30.0,
        40.0,
        50.0,
        20.0,
        30.0,
        40.0,
        50.0,
        20.0,
        30.0,
        40.0,
        50.0,
    ])


@pytest.mark.parametrize(
    "theta", [0.0, math.pi / 2, math.pi, -math.pi / 2, 3 * math.pi / 2]
)
def test_absolute_coordinates_are_exact_at_right_angles(theta):
    scan = default_scan(theta)
    scan.metadata.grid.x0 = -2.4999999999999998e-05
    scan.metadata.grid.y0 = 2.4999999999999998e-05
    scan.metadata.grid.u_length = 4.9999999999999996e-05
    scan.metadata.grid.v_length = 4.9999999999999996e-05
    coordinates = with_absolute_coordinates(scan)

    # Along each grid axis exactly one of x or y varies; the other must be
    # bit-for-bit identical, not merely approximately equal.
    if abs(math.cos(theta)) > 0.5:
        x_key, y_key = "i", "j"
    else:
        x_key, y_key = "j", "i"
    x_per_key = coordinates.group_by(x_key).agg(pl.col("x").n_unique())
    y_per_key = coordinates.group_by(y_key).agg(pl.col("y").n_unique())
    assert x_per_key.get_column("x").max() == 1
    assert y_per_key.get_column("y").max() == 1


def test_missing_theta_can_be_ignored():
    scan = default_scan(None)
    coordinates = with_absolute_coordinates(scan, ignore_missing_theta=True)
    assert coordinates["x"].to_list() == pytest.approx([
        10.0,
        20.0,
        30.0,
        40.0,
        10.0,
        20.0,
        30.0,
        40.0,
        10.0,
        20.0,
        30.0,
        40.0,
    ])
    assert coordinates["y"].to_list() == pytest.approx([
        20.0,
        20.0,
        20.0,
        20.0,
        21.0,
        21.0,
        21.0,
        21.0,
        22.0,
        22.0,
        22.0,
        22.0,
    ])


def test_absolute_coordinates_single_line_works():
    grid = SimpleNamespace(
        theta=0,
        x0=10.0,
        y0=20.0,
        u_length=30.0,
        v_length=0.0,
        i_length=4,
        j_length=1,
    )
    scan = SimpleNamespace(
        metadata=SimpleNamespace(grid=grid),
        data=pl.DataFrame({
            "i": [
                0,
                1,
                2,
                3,
            ],
            "j": [
                0,
                0,
                0,
                0,
            ],
        }),
    )
    coordinates = with_absolute_coordinates(scan)
    assert coordinates["x"].to_list() == pytest.approx([
        10.0,
        20.0,
        30.0,
        40.0,
    ])
    assert coordinates["y"].to_list() == pytest.approx([
        20.0,
        20.0,
        20.0,
        20.0,
    ])

    scan.metadata.grid.theta = math.pi
    coordinates = with_absolute_coordinates(scan)
    assert coordinates["x"].to_list() == pytest.approx([
        10.0,
        0.0,
        -10.0,
        -20.0,
    ])
    assert coordinates["y"].to_list() == pytest.approx([
        20.0,
        20.0,
        20.0,
        20.0,
    ])

    scan.metadata.grid.theta = math.pi / 2
    coordinates = with_absolute_coordinates(scan)
    assert coordinates["x"].to_list() == pytest.approx([
        10.0,
        10.0,
        10.0,
        10.0,
    ])
    assert coordinates["y"].to_list() == pytest.approx([
        20.0,
        30.0,
        40.0,
        50.0,
    ])


def scan_with_height(theta):
    scan = default_scan(theta)
    # Height encodes the grid position, so the image layout can be checked.
    scan.data = scan.data.with_columns((pl.col("i") + 10 * pl.col("j")).alias("height"))
    return scan


def test_imshow_grid_indices():
    scan = scan_with_height(0.0)
    fig = imshow(scan.data, "height")
    image = fig.data[0]
    assert list(image.x) == [0, 1, 2, 3]
    assert list(image.y) == [0, 1, 2]
    assert image.z.tolist() == [[0, 1, 2, 3], [10, 11, 12, 13], [20, 21, 22, 23]]


def test_imshow_absolute_coordinates_unrotated():
    df = with_absolute_coordinates(scan_with_height(0.0))
    image = imshow(df, "height", x="x", y="y").data[0]
    assert list(image.x) == pytest.approx([10.0, 20.0, 30.0, 40.0])
    assert list(image.y) == pytest.approx([20.0, 21.0, 22.0])
    assert image.z.tolist() == [[0, 1, 2, 3], [10, 11, 12, 13], [20, 21, 22, 23]]


def test_imshow_absolute_coordinates_rotated_90():
    # x = 10 - j, y = 20 + 10 i: columns follow j (descending x), rows follow i.
    df = with_absolute_coordinates(scan_with_height(math.pi / 2))
    image = imshow(df, "height", x="x", y="y").data[0]
    assert list(image.x) == pytest.approx([8.0, 9.0, 10.0])
    assert list(image.y) == pytest.approx([20.0, 30.0, 40.0, 50.0])
    assert image.z.tolist() == [[20, 10, 0], [21, 11, 1], [22, 12, 2], [23, 13, 3]]


def test_imshow_absolute_coordinates_rotated_minus_90():
    # x = 10 + j, y = 20 - 10 i: columns follow j, rows follow i (descending y).
    df = with_absolute_coordinates(scan_with_height(-math.pi / 2))
    image = imshow(df, "height", x="x", y="y").data[0]
    assert list(image.x) == pytest.approx([10.0, 11.0, 12.0])
    assert list(image.y) == pytest.approx([-10.0, 0.0, 10.0, 20.0])
    assert image.z.tolist() == [[3, 13, 23], [2, 12, 22], [1, 11, 21], [0, 10, 20]]


def test_imshow_missing_point_is_blank():
    scan = scan_with_height(0.0)
    df = scan.data.filter(~((pl.col("i") == 1) & (pl.col("j") == 2)))
    z = imshow(df, "height").data[0].z
    assert math.isnan(z[2][1])
    assert z[2][0] == 20


def unit_scan_with_height(theta):
    scan = scan_with_height(theta)
    scan.metadata.grid.u_length = 3.0
    scan.metadata.grid.v_length = 2.0
    return scan


def pixel_at(image, x, y):
    """Value of the image pixel nearest to (x, y)."""
    col = min(range(len(image.x)), key=lambda k: abs(image.x[k] - x))
    row = min(range(len(image.y)), key=lambda k: abs(image.y[k] - y))
    return image.z[row][col]


def test_imshow_oblique_rotation_shows_each_point():
    # cos = 0.8, sin = 0.6 with unit grid steps.
    df = with_absolute_coordinates(unit_scan_with_height(math.atan2(3, 4)))
    image = imshow(df, "height", x="x", y="y").data[0]
    assert len(image.x) > 4 and len(image.y) > 3
    for row in df.iter_rows(named=True):
        assert pixel_at(image, row["x"], row["y"]) == row["height"]


def test_imshow_oblique_rotation_outside_is_black():
    df = with_absolute_coordinates(unit_scan_with_height(math.atan2(3, 4)))
    fig = imshow(df, "height", x="x", y="y")
    assert fig.layout.plot_bgcolor == "black"
    image = fig.data[0]
    # Bottom-left corner of the bounding box lies outside the rotated scan.
    assert math.isnan(image.z[0][0])
    covered = sum(not math.isnan(v) for row in image.z for v in row)
    assert 0 < covered < len(image.x) * len(image.y)


def test_imshow_oblique_single_line():
    scan = unit_scan_with_height(math.pi / 4)
    scan.data = scan.data.filter(pl.col("j") == 0)
    scan.metadata.grid.j_length = 1
    df = with_absolute_coordinates(scan)
    image = imshow(df, "height", x="x", y="y").data[0]
    for row in df.iter_rows(named=True):
        assert pixel_at(image, row["x"], row["y"]) == row["height"]


def test_imshow_non_affine_axes_raise():
    df = scan_with_height(0.0).data.with_columns((pl.col("i") ** 2).alias("x"))
    with pytest.raises(ValueError, match="affine"):
        imshow(df, "height", x="x", y="j")
