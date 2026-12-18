import math

import jpk_reader_rs as reader
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import polars as pl


def min_to_zero(df: pl.DataFrame, ch: str) -> pl.DataFrame:
    """Translate a channel's values so the minimum value is 0.

    Args:
        df (pl.DataFrame): Dataframe.
        ch (str): Channel.

    Returns:
        pl.DataFrame: Dataframe with translated channel values.
    """
    return df.with_columns((pl.col(ch) - pl.col(ch).min()).alias(ch))


def _snap_unit(v: float, tol: float = 1e-12) -> float:
    """Snap a trigonometric value to exactly 0 or ±1 when within `tol` of it.

    Removes floating-point residue at multiples of 90°, e.g. `cos(pi / 2) == 6.1e-17`,
    which would otherwise make coordinates along a grid axis differ in the last bit.
    """
    if abs(v) < tol:
        return 0.0
    if abs(abs(v) - 1.0) < tol:
        return math.copysign(1.0, v)
    return v


def with_relative_coordinates(img: reader.scan.Scan) -> pl.DataFrame:
    i_length = img.metadata.grid.i_length
    if i_length is None:
        i_length = 1
        i_steps = img.data.get_column("i").max() - img.data.get_column("i").min()
    else:
        i_steps = i_length - 1

    j_length = img.metadata.grid.j_length
    if j_length is None:
        j_length = 1
        j_steps = img.data.get_column("j").max() - img.data.get_column("j").min()
    else:
        j_steps = j_length - 1

    if i_steps == 0:
        u = pl.zeros(i_length)
    else:
        u = pl.col("i") * img.metadata.grid.u_length / i_steps

    if j_steps == 0:
        v = pl.zeros(j_length)
    else:
        v = pl.col("j") * img.metadata.grid.v_length / j_steps

    return img.data.with_columns(
        u.alias("u"),
        v.alias("v"),
    ).select("i", "j", "u", "v", pl.exclude("i", "j", "u", "v"))


def with_absolute_coordinates(
    img: reader.scan.Scan, ignore_missing_theta: bool = False
) -> pl.DataFrame:
    """Calculate absolute coordinates of an image.

    Args:
        img (jpk_reader_rs.scan.Scan): JPK scan.
        ignore_missing_theta (bool, optional): If `True` and theta is missing from scan metadata,
            assumes an angle of 0. If `False`, raises an error. Defaults to `False`.

    Returns:
        pl.DataFrame: Image data with absolute `x` and `y` coordinates added as columns.
    """
    # TODO: Account for `img.metadata.grid.reflect`.
    STAGE_OFFSET_PROPERTY_GROUP_KEY = (
        "xy-scanner-position-map.xy-scanner.sample-scanner.scanner-displacement"
    )

    theta = img.metadata.grid.theta
    if theta is None:
        if ignore_missing_theta:
            theta = 0.0
        else:
            raise ValueError("Missing theta")

    i_length = img.metadata.grid.i_length
    if i_length is None:
        i_length = 1
        i_steps = img.data.get_column("i").max() - img.data.get_column("i").min()
    else:
        i_steps = i_length - 1

    j_length = img.metadata.grid.j_length
    if j_length is None:
        j_length = 1
        j_steps = img.data.get_column("j").max() - img.data.get_column("j").min()
    else:
        j_steps = j_length - 1

    if i_steps == 0:
        i_offset = pl.col("i")
    else:
        i_offset = pl.col("i") * img.metadata.grid.u_length / i_steps

    if j_steps == 0:
        j_offset = pl.col("j")
    else:
        j_offset = pl.col("j") * img.metadata.grid.v_length / j_steps

    stage_offset_x = 0
    stage_offset_y = 0
    stage_offset = img.metadata.property_group(STAGE_OFFSET_PROPERTY_GROUP_KEY)
    if "x" in stage_offset:
        stage_offset_x = float(stage_offset["x"])
    if "y" in stage_offset:
        stage_offset_y = float(stage_offset["y"])

    cos_theta = _snap_unit(math.cos(theta))
    sin_theta = _snap_unit(math.sin(theta))

    return img.data.with_columns(
        (
            stage_offset_x
            + img.metadata.grid.x0
            + i_offset * cos_theta
            - j_offset * sin_theta
        ).alias("x"),
        (
            stage_offset_y
            + img.metadata.grid.y0
            + i_offset * sin_theta
            + j_offset * cos_theta
        ).alias("y"),
    ).select("i", "j", "x", "y", pl.exclude("i", "j", "x", "y"))


def with_coordinates(
    img: reader.scan.Scan, ignore_missing_theta: bool = False
) -> pl.DataFrame:
    rel = with_relative_coordinates(img)
    abs = with_absolute_coordinates(img)
    return abs.with_columns(
        rel.get_column("u"),
        rel.get_column("v"),
    ).select("i", "j", "u", "v", pl.exclude("i", "j", "u", "v"))


def _grid_transform(df: pl.DataFrame, x: str, y: str) -> tuple[np.ndarray, np.ndarray]:
    """Fit the affine map from grid indices (`i`, `j`) to the plot coordinates (`x`, `y`).

    Returns:
        tuple[np.ndarray, np.ndarray]: `(origin, basis)` such that
            `[x, y] = origin + basis @ [i, j]`. The columns of `basis` are the
            steps in (`x`, `y`) for one step in `i` and in `j`.

    Raises:
        ValueError: If `x` and `y` are not affine in `i` and `j`.
    """
    ij = df.select("i", "j").to_numpy().astype(float)
    xy = df.select(x, y).to_numpy().astype(float)

    i_varies = df.get_column("i").n_unique() > 1
    j_varies = df.get_column("j").n_unique() > 1
    design = np.column_stack(
        [np.ones(len(ij))]
        + ([ij[:, 0]] if i_varies else [])
        + ([ij[:, 1]] if j_varies else [])
    )
    coeffs, *_ = np.linalg.lstsq(design, xy, rcond=None)
    origin = coeffs[0]
    steps = list(coeffs[1:])

    residual = np.abs(design @ coeffs - xy).max()
    scale = max(np.abs(xy).max(), np.abs(xy - origin).max(), 1e-300)
    if residual > 1e-9 * scale:
        raise ValueError(
            f"`{x}` and `{y}` must be affine in the grid indices `i` and `j`, "
            "e.g. the absolute coordinates from `with_absolute_coordinates`."
        )

    # A grid axis with a single point has no step: make it perpendicular to the
    # other axis, with the same length, so the line is drawn one pixel wide.
    if i_varies and j_varies:
        i_step, j_step = steps
    elif i_varies:
        (i_step,) = steps
        j_step = np.array([-i_step[1], i_step[0]])
    elif j_varies:
        (j_step,) = steps
        i_step = np.array([j_step[1], -j_step[0]])
    else:
        i_step, j_step = np.array([1.0, 0.0]), np.array([0.0, 1.0])

    basis = np.column_stack([i_step, j_step])
    if abs(np.linalg.det(basis)) < 1e-12 * np.abs(basis).max() ** 2:
        raise ValueError(f"`{x}` and `{y}` do not span a 2D image.")
    return origin, basis


def _pixel_steps(basis: np.ndarray) -> tuple[float, float]:
    """Pixel size along x and y for resampling the scan onto an axis-aligned grid.

    Starts from the scan's resolution along each axis (the shortest grid step with
    a component along it), then shrinks both by the least factor for which a pixel
    fits inside the cell of every scan point (the parallelogram spanned by one grid
    step either way). Every cell then contains a pixel center, so no scan point is
    lost. At multiples of 90° no shrinking is needed and the pixels coincide with
    the scan points.
    """
    steps = []
    for axis in (0, 1):
        components = np.abs(basis[axis])
        along = components > 1e-9 * components.max()
        steps.append(np.linalg.norm(basis[:, along], axis=0).min())
    steps = np.array(steps)

    # A pixel of half-size `steps / 2` centered on `p` stays within the cell of the
    # nearest point if `|row @ d| <= 1/2` for every row of the inverse basis and
    # every offset `|d| <= steps / 2`, i.e. `|row| @ steps <= 1`.
    reach = (np.abs(np.linalg.inv(basis)) @ steps).max()
    # Tolerance so right angles are not shrunk by floating-point noise.
    if reach > 1 + 1e-9:
        steps = steps / reach
    return float(steps[0]), float(steps[1])


def _pixel_coordinates(
    data: np.ndarray, lo: float, hi: float, step: float
) -> np.ndarray:
    """Evenly spaced pixel coordinates from `lo` to `hi`.

    Coordinates within a tiny fraction of a pixel of a value in `data` are snapped
    to it, so axes aligned with the scan show the exact scan coordinates.
    """
    coords = lo + step * np.arange(round((hi - lo) / step) + 1)
    data = np.unique(data)
    above = np.clip(np.searchsorted(data, coords), 0, len(data) - 1)
    below = np.clip(above - 1, 0, None)
    nearest = np.where(
        np.abs(data[below] - coords) < np.abs(data[above] - coords),
        data[below],
        data[above],
    )
    snap = np.abs(nearest - coords) < 1e-6 * step
    coords[snap] = nearest[snap]
    return coords


def imshow(
    df: pl.DataFrame, ch: str, x: str = "i", y: str = "j", **kwargs
) -> go.Figure:
    """Plot data as an image.

    `x` and `y` may be any columns that are affine in the grid indices `i` and `j`,
    e.g. the absolute coordinates from `with_absolute_coordinates`, at any rotation.
    The scan is resampled onto an axis-aligned pixel grid by nearest neighbor:
    at multiples of 90° the pixels coincide with the scan points; at other angles
    each pixel takes the value of the scan point it falls in. Pixels that are not
    covered by a scan point, including grid points missing from `df`, are black.

    Args:
        df (pl.DataFrame): Dataframe.
        ch (str): Channel name for color value.
        x (str, optional): Channel name of x axis values. Defaults to "i".
        y (str, optional): Channel name of y axis values. Defaults to "j".

    Returns:
        go.Figure: Image.

    Raises:
        ValueError: If `x` and `y` are not affine in `i` and `j`.
    """
    origin, basis = _grid_transform(df, x, y)

    # Scan values on the dense (i, j) grid; missing points are NaN.
    i = df.get_column("i").to_numpy()
    j = df.get_column("j").to_numpy()
    i_min, j_min = i.min(), j.min()
    grid = np.full((i.max() - i_min + 1, j.max() - j_min + 1), np.nan)
    grid[i - i_min, j - j_min] = df.get_column(ch).to_numpy()

    # Axis-aligned output pixels covering the scan.
    x_step, y_step = _pixel_steps(basis)
    x_lo, y_lo = df.select(pl.col(x).min(), pl.col(y).min()).row(0)
    x_hi, y_hi = df.select(pl.col(x).max(), pl.col(y).max()).row(0)
    x_vals = _pixel_coordinates(df.get_column(x).to_numpy(), x_lo, x_hi, x_step)
    y_vals = _pixel_coordinates(df.get_column(y).to_numpy(), y_lo, y_hi, y_step)

    # Nearest scan point for each pixel.
    px_x, px_y = np.meshgrid(x_vals, y_vals)
    pixels = np.stack([px_x.ravel(), px_y.ravel()]) - origin[:, None]
    pi, pj = np.rint(np.linalg.solve(basis, pixels)).astype(int)
    pi -= i_min
    pj -= j_min
    inside = (pi >= 0) & (pi < grid.shape[0]) & (pj >= 0) & (pj < grid.shape[1])
    image = np.full(pi.shape, np.nan)
    image[inside] = grid[pi[inside], pj[inside]]

    fig = px.imshow(
        image.reshape(px_x.shape),
        x=x_vals,
        y=y_vals,
        origin="lower",
        labels={"x": x, "y": y, "color": ch},
        **kwargs,
    )
    # Pixels without data are NaN, which plotly leaves transparent.
    fig.update_layout(plot_bgcolor="black")
    fig.update_xaxes(showgrid=False, zeroline=False)
    fig.update_yaxes(showgrid=False, zeroline=False)
    return fig
