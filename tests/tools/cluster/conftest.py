"""Fixtures for the cluster tests."""

import numpy as np
import pytest
from spatialdata import SpatialData
from spatialdata.models import Image2DModel
from spatialdata.transformations import (
    Identity,
    Scale,
    Sequence,
    Translation,
    set_transformation,
)
from xarray import DataArray


@pytest.fixture(name="domain_sdata")
def fixture_domain_sdata(
    request: pytest.FixtureRequest, two_sample_sdata: SpatialData
) -> SpatialData:
    """`two_sample_sdata` with spatial domains planted in each sample table.

    Accepts `param` from `request` as the number of domains, 2 by default. The 30 table rows
    split into that many equal runs of consecutive rows, each a band of whole spot rows: rows
    0 to 14 and 15 to 29 for two domains. `obs["domain"]` holds each row's domain number, and
    `obsm["X_pca"]` is 30 by 10, seeded normal noise of scale 0.5 around 3 times it. A
    project table is left as it is.
    """
    n_domains = getattr(request, "param", 2)
    rng = np.random.default_rng(0)
    domains = np.repeat(np.arange(n_domains), 30 // n_domains)
    for table in (two_sample_sdata["pt01_rna"], two_sample_sdata["pt02_rna"]):
        table.obs["domain"] = domains
        table.obsm["X_pca"] = rng.normal(3.0 * domains[:, None], 0.5, size=(30, 10))
    return two_sample_sdata


@pytest.fixture(name="spot_pixels")
def fixture_spot_pixels(
    request: pytest.FixtureRequest, domain_sdata: SpatialData
) -> np.ndarray:
    """The `(c, y, x)` pixels of `pt01_image`.

    Accepts `param` from `request` as the value given to the one pixel under each `pt01`
    spot; without it the pixels are left as they are.
    """
    pixels = domain_sdata["pt01_image"].to_numpy()
    shapes = domain_sdata["pt01_shapes"]
    rows, cols = (
        np.floor(shapes.geometry.y).astype(int),
        np.floor(shapes.geometry.x).astype(int),
    )
    pixels[:, rows, cols] = getattr(request, "param", pixels[:, rows, cols])
    return pixels


@pytest.fixture(
    params=[
        pytest.param((1, Identity, ()), id="plain"),
        pytest.param((1, Translation, ([100.5, 200.25], ("x", "y"))), id="translated"),
        pytest.param((2, Identity, ()), id="scale1"),
        pytest.param((2, Translation, ([100.0, 200.0], ("x", "y"))), id="translated-scale1"),
    ]
)
def placed_sdata(
    request: pytest.FixtureRequest, domain_sdata: SpatialData, spot_pixels: np.ndarray
) -> tuple[SpatialData, dict]:
    """`domain_sdata` with `pt01_image` rebuilt from `spot_pixels` and placed with its spots.

    Each case is an upsampling factor and a transformation. The image is upsampled by the
    factor and built with pixel-center coordinates, with a second scale coarser by the
    factor when it is above 1; image and spots are placed by the transformation, the spots
    scaled by the factor first. Also returns the selection reading the image at the scale
    that undoes the factor.
    """
    factor, placement, args = request.param
    pixels = spot_pixels.repeat(factor, axis=1).repeat(factor, axis=2)
    _, height, width = pixels.shape
    coords = {"y": np.arange(height) + 0.5, "x": np.arange(width) + 0.5}
    image = DataArray(pixels, dims=("c", "y", "x"), coords=coords)
    domain_sdata.images["pt01_image"] = Image2DModel.parse(
        image,
        c_coords=domain_sdata["pt01_image"].coords["c"].values,
        scale_factors=[factor] if factor > 1 else None,
        transformations={"global": placement(*args)},
    )
    scale = Scale([factor, factor], axes=("x", "y"))
    set_transformation(
        domain_sdata["pt01_shapes"], Sequence([scale, placement(*args)]), "global"
    )
    return domain_sdata, {"images": {"pt01_image": {"scale": int(np.log2(factor))}}}
