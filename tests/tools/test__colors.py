"""Tests for Sidus color map normalization utilities."""

from collections.abc import Callable

import dask.array as da
import numpy as np
import pandas as pd
import pytest
from matplotlib import colors as mcolors
from matplotlib.pyplot import get_cmap
from xarray import DataArray

from sidus.shared._constants import MIFDEFCONST
from sidus.tools._colors import (
    Color,
    ColorMapNormalizer,
    ColorTransform,
    DataFrameColorMapNormalizer,
    ImageColorMapNormalizer,
    MultiChannelAsinhNorm,
    _reshape_param_to_ndim,
    validate_dataframe_cmap,
    validate_image_cmap,
)

VALUES = ("a", "b")
BACKENDS = ("geopandas", "datashader", "bokeh", "image")
DATAFRAME_BACKENDS = ("geopandas", "datashader", "bokeh")


def _dataframe_cmap() -> pd.DataFrame:
    """Build an intentionally unsorted dataframe colormap fixture."""
    return pd.DataFrame(
        {
            "group": ["b", "a"],
            "layer": ["b", "a"],
            "color": ["#0000ff", "#ff0000"],
        }
    )


def _dataframe_values() -> pd.DataFrame:
    """Build dataframe values whose sorted unique categories are a, b."""
    return pd.DataFrame({"group": ["b", "a"]})


def _integer_dataframe_cmap() -> pd.DataFrame:
    """Build an intentionally unsorted integer dataframe colormap fixture."""
    return pd.DataFrame(
        {
            "group": [2, 1],
            "layer": [2, 1],
            "color": ["#0000ff", "#ff0000"],
        }
    )


def _red_blue_rgbs() -> tuple[tuple[float, float, float], ...]:
    """Return red and blue RGB triples as normalized floats."""
    return ((1.0, 0.0, 0.0), (0.0, 0.0, 1.0))


def _tab10_rgbs() -> tuple[tuple[float, float, float], ...]:
    """Return the first two colors from Matplotlib's tab10 colormap."""
    return tuple(
        mcolors.to_rgb(color) for color in get_cmap("tab10").colors[:2]
    )


def _hex_colors(rgbs: tuple[tuple[float, float, float], ...]) -> list[str]:
    """Convert normalized RGB triples to hex strings."""
    return [mcolors.to_hex(rgb) for rgb in rgbs]


def _byte_rgbs(
    rgbs: tuple[tuple[float, float, float], ...],
) -> list[tuple[int, int, int]]:
    """Convert normalized RGB triples to byte RGB triples."""
    return [tuple(round(channel * 255) for channel in rgb) for rgb in rgbs]


def _assert_backend_output(
    out,
    *,
    backend: str,
    expected_rgbs: tuple[tuple[float, float, float], ...],
) -> None:
    """Assert normalized colors match the requested backend format."""
    if backend == "geopandas":
        assert isinstance(out, mcolors.ListedColormap)
        np.testing.assert_allclose(out.colors, expected_rgbs)
        return
    #
    if backend == "datashader":
        assert out == dict(zip(VALUES, _byte_rgbs(expected_rgbs), strict=True))
        return
    #
    if backend == "bokeh":
        assert out == _hex_colors(expected_rgbs)
        return
    #
    if backend == "image":
        np.testing.assert_allclose(out, np.asarray(expected_rgbs))
        return
    #
    raise AssertionError(f"Unhandled backend {backend!r}.")


CMAP_INPUT_CASES = [
    pytest.param(_dataframe_cmap(), _red_blue_rgbs(), id="dataframe"),
    pytest.param("tab10", _tab10_rgbs(), id="cmap-string"),
    pytest.param(
        mcolors.ListedColormap(["red", "blue"], name="red_blue"),
        _red_blue_rgbs(),
        id="matplotlib-colormap",
    ),
    pytest.param(["red", "blue"], _red_blue_rgbs(), id="matplotlib-colors"),
    pytest.param(
        [(1.0, 0.0, 0.0), (0.0, 0.0, 1.0)],
        _red_blue_rgbs(),
        id="float-rgb-list",
    ),
    pytest.param(
        ((255, 0, 0), (0, 0, 255)), _red_blue_rgbs(), id="byte-rgb-tuple"
    ),
    pytest.param(
        np.asarray([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]),
        _red_blue_rgbs(),
        id="float-rgb-array",
    ),
]

INTEGER_CMAP_INPUT_CASES = [
    pytest.param(_integer_dataframe_cmap(), _red_blue_rgbs(), id="dataframe"),
    pytest.param({1: "#ff0000", 2: "#0000ff"}, _red_blue_rgbs(), id="mapping"),
    *CMAP_INPUT_CASES[1:],
]


class TestNormalizeColorValue:
    """Coverage for canonical color value normalization."""

    @pytest.mark.parametrize(
        ("color", "expected"),
        [
            ("#ff0000", (1.0, 0.0, 0.0)),
            ((0.0, 1.0, 0.0), (0.0, 1.0, 0.0)),
            ((0, 0, 255), (0.0, 0.0, 1.0)),
            ((255, 0, 0, 128), (1.0, 0.0, 0.0)),
        ],
    )
    def test_return_float_rgb_when_color_is_supported(self, color, expected):
        """Supported color forms should normalize to float RGB triples."""
        out = Color.from_color_input(color)
        assert out.rgb == pytest.approx(expected)
        assert out.hex == mcolors.to_hex(expected)

    @pytest.mark.parametrize("color", [(1, 2), (-1, 0, 0)])
    def test_raise_when_color_values_are_invalid(self, color):
        """Invalid color lengths and ranges should fail fast."""
        with pytest.raises(ValueError, match="'cmap' color is invalid"):
            Color.from_color_input(color)


class TestColorMapNormalizer:
    """Coverage for normalized maps and backend exports."""

    @pytest.mark.parametrize(("cmap", "expected_rgbs"), CMAP_INPUT_CASES)
    def test_normalize_supported_color_map_input_types(
        self, cmap, expected_rgbs
    ):
        """Supported cmap inputs should normalize to NormalizedColorMaps."""
        out = ColorMapNormalizer(
            cmap, values=VALUES, n_colors=2, column_name="group"
        ).normalize()
        assert out.values == VALUES
        np.testing.assert_allclose(
            [color.rgb for color in out.colors], expected_rgbs
        )

    @pytest.mark.parametrize("backend", BACKENDS)
    @pytest.mark.parametrize(("cmap", "expected_rgbs"), CMAP_INPUT_CASES)
    def test_export_supported_color_map_input_types_through_all_backends(
        self, cmap, expected_rgbs, backend
    ):
        """Supported cmap inputs should export through every backend."""
        normalizer = ColorMapNormalizer(
            cmap, values=VALUES, n_colors=2, column_name="group"
        )
        backend_exports: dict[str, Callable[[], object]] = {
            "geopandas": normalizer.to_geopandas,
            "datashader": normalizer.to_datashader,
            "bokeh": normalizer.to_bokeh,
            "image": normalizer.to_image_matrix,
        }
        out = backend_exports[backend]()
        _assert_backend_output(
            out, backend=backend, expected_rgbs=expected_rgbs
        )

    def test_sort_when_mapping_keys_are_not_provided(self):
        """Mapping-backed categories should use sorted keys without values."""
        cmap = {"b": "#0000ff", "a": "#ff0000"}
        out = ColorMapNormalizer(cmap).normalize()
        assert out.values == ("a", "b")

    def test_ignore_extra_mapping_keys_when_values_are_provided(self):
        """Extra mapping keys should not affect required value alignment."""
        cmap = {"a": "#ff0000", "b": "#0000ff", "extra": "#00ff00"}
        out = ColorMapNormalizer(cmap, values=["b", "a"]).normalize()
        assert out.values == ("b", "a")
        assert [color.hex for color in out.colors] == ["#0000ff", "#ff0000"]

    def test_raise_when_mapping_keys_are_missing(self):
        """Mapping-backed cmaps require a color for each value."""
        cmap = {"a": "#ff0000", "b": "#0000ff"}
        with pytest.raises(ValueError, match="A color must be provided "):
            ColorMapNormalizer(cmap, values=["a", "b", "c"]).normalize()

    @pytest.mark.parametrize(
        ("cmap", "column_name", "match"),
        [
            (_dataframe_cmap(), None, "but got column_name=None"),
            (
                pd.DataFrame({"group": ["a"], "fill": ["#ff0000"]}),
                "group",
                "must contain a 'color' column",
            ),
            (_dataframe_cmap(), "missing", "specified by column_name"),
        ],
    )
    def test_raise_when_dataframe_color_map_schema_is_invalid(
        self, cmap, column_name, match
    ):
        """DataFrame cmap inputs require a color and column_name column."""
        with pytest.raises(ValueError, match=match):
            ColorMapNormalizer(
                cmap, values=VALUES, column_name=column_name
            ).normalize()

    def test_raise_when_user_list_is_too_short(self):
        """User-provided lists should not be auto-extended."""
        with pytest.raises(ValueError, match="2 but n_colors=3"):
            ColorMapNormalizer(["red", "blue"], n_colors=3).normalize()


class TestDataFrameColorMapNormalizer:
    """Coverage for dataframe-aware plotting color map normalization."""

    @pytest.mark.parametrize("backend", DATAFRAME_BACKENDS)
    @pytest.mark.parametrize(("cmap", "expected_rgbs"), CMAP_INPUT_CASES)
    def test_validate_supported_color_map_input_types_through_all_backends(
        self, cmap, expected_rgbs, backend
    ):
        """Supported cmap inputs should export through dataframe backends."""
        out = DataFrameColorMapNormalizer(
            cmap=cmap,
            column="group",
            data_df=_dataframe_values(),
            plotting_backend=backend,
        ).validate_cmap()
        _assert_backend_output(
            out, backend=backend, expected_rgbs=expected_rgbs
        )

    @pytest.mark.parametrize("backend", DATAFRAME_BACKENDS)
    @pytest.mark.parametrize(("cmap", "expected_rgbs"), CMAP_INPUT_CASES)
    def test_validate_dataframe_cmap_wrapper_through_all_backends(
        self, cmap, expected_rgbs, backend
    ):
        """The public dataframe cmap wrapper should preserve backend exports."""
        out = validate_dataframe_cmap(
            cmap=cmap,
            column="group",
            data_df=_dataframe_values(),
            plotting_backend=backend,
        )
        _assert_backend_output(
            out, backend=backend, expected_rgbs=expected_rgbs
        )

    def test_preserve_categorical_order_when_dataframe_column_is_categorical(
        self,
    ):
        """Categorical columns should define value order for dataframe cmaps."""
        data_df = pd.DataFrame(
            {
                "group": pd.Categorical(
                    ["b", "a"], categories=["b", "a"], ordered=True
                )
            }
        )
        out = DataFrameColorMapNormalizer(
            cmap=_dataframe_cmap(),
            column="group",
            data_df=data_df,
            plotting_backend="bokeh",
        ).validate_cmap()
        assert out == ["#0000ff", "#ff0000"]

    def test_raise_when_dataframe_or_mapping_color_map_has_no_column(self):
        """DataFrame and mapping cmaps require a column for value alignment."""
        with pytest.raises(ValueError, match="is a mapping or dataframe"):
            DataFrameColorMapNormalizer(
                cmap=_dataframe_cmap(), data_df=_dataframe_values()
            ).validate_cmap()

    def test_raise_when_plotting_backend_is_unsupported(self):
        """Only geopandas, datashader, and bokeh dataframe exports are valid."""
        with pytest.raises(ValueError, match="Unsupported plotting_backend"):
            DataFrameColorMapNormalizer(
                cmap=_dataframe_cmap(),
                column="group",
                data_df=_dataframe_values(),
                plotting_backend="unknown",
            ).validate_cmap()


class TestImageColorMapNormalizer:
    """Coverage for image color map normalization."""

    @pytest.mark.parametrize(
        ("normalizer_factory", "values"),
        [
            pytest.param(
                lambda cmap, values: ImageColorMapNormalizer(
                    cmap, values=values, n_channels=2
                ).validate_cmap(),
                VALUES,
                id="class-string-values",
            ),
            pytest.param(
                lambda cmap, values: validate_image_cmap(
                    cmap, values=values, n_colors=2
                ),
                VALUES,
                id="wrapper-string-values",
            ),
        ],
    )
    @pytest.mark.parametrize(("cmap", "expected_rgbs"), CMAP_INPUT_CASES)
    def test_normalize_supported_color_map_input_types_to_image_matrix(
        self, cmap, expected_rgbs, normalizer_factory, values
    ):
        """Supported cmap inputs should normalize through image pathways."""
        out = normalizer_factory(cmap, values)
        _assert_backend_output(
            out, backend="image", expected_rgbs=expected_rgbs
        )

    @pytest.mark.parametrize(
        "normalizer_factory",
        [
            pytest.param(
                lambda cmap, values: ImageColorMapNormalizer(
                    cmap, values=values, n_channels=2
                ).validate_cmap(),
                id="class",
            ),
            pytest.param(
                lambda cmap, values: validate_image_cmap(
                    cmap, values=values, n_colors=2
                ),
                id="wrapper",
            ),
        ],
    )
    @pytest.mark.parametrize(
        ("cmap", "expected_rgbs"), INTEGER_CMAP_INPUT_CASES
    )
    def test_normalize_supported_color_map_input_types_with_integer_values(
        self, cmap, expected_rgbs, normalizer_factory
    ):
        """Image cmap inputs should normalize when values are integers."""
        out = normalizer_factory(cmap, (1, 2))
        _assert_backend_output(
            out, backend="image", expected_rgbs=expected_rgbs
        )

    @pytest.mark.parametrize("n_channels", sorted(MIFDEFCONST.MIXING_MATRIX))
    @pytest.mark.parametrize(
        "values_factory",
        [
            pytest.param(
                lambda n_channels: tuple(
                    f"marker_{i}" for i in range(n_channels)
                ),
                id="string-values",
            ),
            pytest.param(
                lambda n_channels: tuple(range(1, n_channels + 1)),
                id="integer-values",
            ),
        ],
    )
    def test_use_exact_default_mixing_matrix_when_channel_count_has_key(
        self, n_channels, values_factory
    ):
        """Default image cmaps should use exact known mixing matrices."""
        values = values_factory(n_channels)

        out = ImageColorMapNormalizer(
            None, values=values, n_channels=n_channels
        ).validate_cmap()

        expected = np.asarray(
            [
                mcolors.to_rgb(color)
                for color in MIFDEFCONST.MIXING_MATRIX[n_channels].values()
            ]
        )
        np.testing.assert_allclose(out, expected)

    def test_extend_default_image_cmap_when_needed(self):
        """Default image palettes may be extended beyond nine channels."""
        out = validate_image_cmap(None, n_colors=10)
        assert out.shape == (10, 3)


class TestReshapeParamToNdim:
    """Coverage for channel-parameter broadcasting helpers."""

    def test_return_scalar_array_when_value_is_scalar(self):
        """Scalar values should remain scalar-shaped after normalization."""
        out = _reshape_param_to_ndim(2.0, ndim=3, channel_axis=-1)
        assert out.shape == ()
        assert out == pytest.approx(2.0)

    @pytest.mark.parametrize(
        ("channel_axis", "expected_shape"),
        [
            pytest.param(-1, (1, 1, 3), id="negative-last-axis"),
            pytest.param(0, (3, 1, 1), id="first-axis"),
            pytest.param(1, (1, 3, 1), id="middle-axis"),
        ],
    )
    def test_reshape_numpy_vector_to_channel_axis(
        self, channel_axis, expected_shape
    ):
        """NumPy vectors should reshape for channel-axis broadcasting."""
        values = np.asarray([1.0, 2.0, 3.0])

        out = _reshape_param_to_ndim(values, ndim=3, channel_axis=channel_axis)

        assert out.shape == expected_shape
        np.testing.assert_array_equal(out.ravel(), values)

    def test_reshape_dask_vector_lazily_to_channel_axis(self):
        """Dask vectors should stay lazy and reshape like NumPy vectors."""
        values = da.from_array(np.asarray([1.0, 2.0, 3.0]), chunks=(3,))

        out = _reshape_param_to_ndim(values, ndim=4, channel_axis=1)

        assert isinstance(out, da.Array)
        assert out.shape == (1, 3, 1, 1)
        np.testing.assert_array_equal(out.compute().ravel(), values.compute())


class TestMultiChannelAsinhNorm:
    """Coverage for multichannel asinh normalization behavior."""

    def test_normalize_per_channel_values_when_input_is_numpy(self):
        """NumPy values should normalize independently for each channel."""
        values = np.asarray(
            [
                [[0.0, 0.0], [1.0, 10.0]],
                [[2.0, 20.0], [4.0, 40.0]],
            ],
            dtype=np.float32,
        )
        norm = MultiChannelAsinhNorm(scaling=2.0, linear_width=2.0)

        out = norm(values)

        transformed = 2.0 * np.arcsinh(values / 2.0)
        t_min = 2.0 * np.arcsinh(np.asarray([0.0, 0.0]) / 2.0)
        t_max = 2.0 * np.arcsinh(np.asarray([4.0, 40.0]) / 2.0)
        expected = (transformed - t_min) / (t_max - t_min)
        np.testing.assert_allclose(out, expected, rtol=1e-6)
        np.testing.assert_allclose(norm.vmin, [0.0, 0.0])
        np.testing.assert_allclose(norm.vmax, [4.0, 40.0])

    def test_normalize_per_channel_values_when_input_is_dask(self):
        """Dask values should stay lazy and match NumPy normalization."""
        values = np.asarray(
            [
                [[0.0, 0.0], [1.0, 10.0]],
                [[2.0, 20.0], [4.0, 40.0]],
            ],
            dtype=np.float32,
        )
        darr = da.from_array(values, chunks=(1, 2, 2))
        norm = MultiChannelAsinhNorm(scaling=2.0, linear_width=2.0)

        out = norm(darr)

        assert isinstance(out, da.Array)
        assert isinstance(norm.vmin, da.Array)
        assert isinstance(norm.vmax, da.Array)
        out = out.compute()
        values = norm(values)
        np.testing.assert_allclose(out, values, rtol=1e-6)

    def test_inverse_round_trips_normalized_numpy_values(self):
        """Inverse should recover values after forward normalization."""
        values = np.asarray(
            [[[0.0, 0.0], [2.0, 20.0]], [[4.0, 40.0], [8.0, 80.0]]],
            dtype=np.float32,
        )
        norm = MultiChannelAsinhNorm(scaling=2.0, linear_width=2.0)

        normalized = norm(values)
        out = norm.inverse(normalized)

        np.testing.assert_allclose(out, values, rtol=1e-5)

    def test_inverse_round_trips_normalized_dask_values(self):
        """Dask inverse should stay lazy and recover normalized values."""
        values = np.asarray(
            [[[0.0, 0.0], [2.0, 20.0]], [[4.0, 40.0], [8.0, 80.0]]],
            dtype=np.float32,
        )
        darr = da.from_array(values, chunks=(1, 2, 2))
        norm = MultiChannelAsinhNorm(scaling=2.0, linear_width=2.0)

        normalized = norm(darr)
        out = norm.inverse(normalized)

        assert isinstance(out, da.Array)
        np.testing.assert_allclose(out.compute(), values, rtol=1e-5)

    def test_map_channel_to_zero_when_vmin_equals_vmax(self):
        """Constant channel values should map to zero like Normalize."""
        values = np.asarray(
            [
                [[1.0, 0.0], [1.0, 10.0]],
                [[1.0, 20.0], [1.0, 40.0]],
            ],
            dtype=np.float32,
        )
        norm = MultiChannelAsinhNorm()

        out = norm(values)

        np.testing.assert_array_equal(out[..., 0], np.zeros((2, 2)))


class TestColorTransformRgbDetection:
    """Coverage for RGB-labeled and marker-like 3-channel image behavior."""

    def test_should_bypass_mixing_when_three_channels_are_rgb_labeled(self):
        """RGB-labeled images should be returned as y-x-c display arrays."""
        image = DataArray(
            np.zeros((3, 2, 2), dtype=float),
            dims=("c", "y", "x"),
            coords={"c": ["r", "g", "b"], "y": [0, 1], "x": [0, 1]},
        )

        out = ColorTransform(image=image).get_display_image()

        assert out.dims == ("y", "x", "c")

    def test_should_mix_when_three_channels_are_marker_labeled(self):
        """Marker-labeled 3-channel images should still use color mixing."""
        image = DataArray(
            np.ones((3, 2, 2), dtype=float),
            dims=("c", "y", "x"),
            coords={"c": ["CD3", "CD8", "DAPI"], "y": [0, 1], "x": [0, 1]},
        )

        out = ColorTransform(
            image=image, ctransform="linear"
        ).get_display_image()

        assert out.shape == (2, 2, 3)


class TestColorTransformValues:
    """Regression coverage for ColorTransform output values."""

    def test_return_original_values_when_image_is_grayscale(self):
        """Two-dimensional images should bypass color transformation."""
        image = DataArray(
            np.asarray([[0.0, 1.0], [2.0, 3.0]]),
            dims=("y", "x"),
            coords={"y": [0, 1], "x": [0, 1]},
        )

        out = ColorTransform(image=image).get_display_image()

        assert out is image
        np.testing.assert_array_equal(out.values, image.values)

    def test_return_transposed_values_when_channels_are_rgb_labeled(self):
        """RGB-labeled images should preserve values while moving c last."""
        image = DataArray(
            np.asarray(
                [
                    [[1, 2], [3, 4]],
                    [[10, 20], [30, 40]],
                    [[100, 110], [120, 130]],
                ],
                dtype=float,
            ),
            dims=("c", "y", "x"),
            coords={"c": ["r", "g", "b"], "y": [0, 1], "x": [0, 1]},
        )

        out = ColorTransform(image=image).get_display_image()

        expected = np.asarray(
            [
                [[1, 10, 100], [2, 20, 110]],
                [[3, 30, 120], [4, 40, 130]],
            ],
            dtype=float,
        )
        assert out.dims == ("y", "x", "c")
        np.testing.assert_array_equal(out.values, expected)

    def test_apply_linear_mixing_values_when_channels_are_marker_labeled(self):
        """Linear marker mixing should dot channel values with the cmap."""
        image = DataArray(
            np.asarray(
                [
                    [[0.1, 0.2], [0.3, 0.4]],
                    [[0.1, 0.2], [0.3, 0.4]],
                ],
                dtype=float,
            ),
            dims=("c", "y", "x"),
            coords={"c": ["marker_a", "marker_b"], "y": [0, 1], "x": [0, 1]},
        )
        cmap = np.asarray([[1.0, 0.0, 0.0], [0.0, 0.5, 0.0]], dtype=float)

        out = ColorTransform(
            image=image, cmap=cmap, ctransform="linear"
        ).get_display_image()

        expected = np.asarray(
            [
                [[0.1, 0.05, 0.0], [0.2, 0.1, 0.0]],
                [[0.3, 0.15, 0.0], [0.4, 0.2, 0.0]],
            ],
            dtype=np.float32,
        )
        assert out.dtype == np.float32
        np.testing.assert_array_equal(out, expected)

    def test_clip_linear_image_values_to_unit_range(self):
        """Mixed RGB values should be clipped to the unit interval."""
        image = DataArray(
            np.asarray([[[300, -1]], [[2, 400]]], dtype=float),
            dims=("c", "y", "x"),
            coords={"c": ["marker_a", "marker_b"], "y": [0], "x": [0, 1]},
        )
        cmap = np.asarray([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=float)

        out = ColorTransform(
            image=image, cmap=cmap, ctransform="linear"
        ).get_display_image()

        expected = np.asarray([[[1, 1, 0], [0, 1, 0]]], dtype=np.float32)
        np.testing.assert_array_equal(out, expected)

    def test_apply_asinh_scaling_values_when_channels_are_marker_labeled(self):
        """Asinh marker mixing should use multichannel normalized values."""
        image = DataArray(
            np.asarray(
                [
                    [[0, 1], [2, 4]],
                    [[1, 2], [3, 6]],
                ],
                dtype=float,
            ),
            dims=("c", "y", "x"),
            coords={"c": ["marker_a", "marker_b"], "y": [0, 1], "x": [0, 1]},
        )
        cmap = np.asarray([[1, 0, 0], [0, 1, 0]], dtype=float)

        out = ColorTransform(
            image=image,
            cmap=cmap,
            ctransform="asinh",
            ctransform_kwargs={"scaling": 10, "contrast": 2, "epslion": 1e-6},
        ).get_display_image()

        transformed = 10 * np.arcsinh(image.values / 0.5)
        t_min = 10 * np.arcsinh(np.asarray([0.0, 1.0]) / 0.5)
        t_max = 10 * np.arcsinh(np.asarray([4.0, 6.0]) / 0.5)
        scaled = (transformed - t_min[:, None, None]) / (
            t_max[:, None, None] - t_min[:, None, None]
        )
        expected = np.asarray(
            np.moveaxis(scaled, 0, -1)[..., [0, 1, 1]],
            dtype=np.float32,
        )
        expected[..., 2] = 0
        np.testing.assert_allclose(out, expected, rtol=1e-6)

    def test_apply_scalar_gamma_to_linear_values(self):
        """Scalar gamma should apply to all channels before color mixing."""
        image = DataArray(
            np.asarray([[[0.25, 1.0]], [[0.5, 0.25]]], dtype=float),
            dims=("c", "y", "x"),
            coords={"c": ["marker_a", "marker_b"], "y": [0], "x": [0, 1]},
        )
        cmap = np.asarray([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=float)

        out = ColorTransform(
            image=image,
            cmap=cmap,
            ctransform="linear",
            ctransform_kwargs={"gamma": 2.0},
        ).get_display_image()

        expected = np.asarray([[[0.0625, 0.25, 0.0], [1.0, 0.0625, 0.0]]])
        np.testing.assert_allclose(out, expected)

    def test_apply_per_channel_gamma_to_linear_values(self):
        """Vector gamma should apply independently per image channel."""
        image = DataArray(
            np.asarray([[[0.25, 0.5]], [[0.25, 0.5]]], dtype=float),
            dims=("c", "y", "x"),
            coords={"c": ["marker_a", "marker_b"], "y": [0], "x": [0, 1]},
        )
        cmap = np.asarray([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=float)

        out = ColorTransform(
            image=image,
            cmap=cmap,
            ctransform="linear",
            ctransform_kwargs={"gamma": [1.0, 2.0]},
        ).get_display_image()

        expected = np.asarray([[[0.25, 0.0625, 0.0], [0.5, 0.25, 0.0]]])
        np.testing.assert_allclose(out, expected)

    def test_remove_gamma_from_transform_kwargs_without_mutating_input(self):
        """Gamma should be stored separately without mutating caller kwargs."""
        image = DataArray(
            np.asarray([[[0, 1]], [[1, 2]]], dtype=float),
            dims=("c", "y", "x"),
            coords={"c": ["marker_a", "marker_b"], "y": [0], "x": [0, 1]},
        )
        kwargs = {"gamma": [1.0, 2.0], "scaling": 3.0}

        ctransform = ColorTransform(
            image=image, ctransform="asinh", ctransform_kwargs=kwargs
        )

        assert kwargs == {"gamma": [1.0, 2.0], "scaling": 3.0}
        assert "gamma" not in ctransform.ctransform_kwargs
        assert ctransform.ctransform_kwargs["scaling"] == 3.0
        np.testing.assert_array_equal(ctransform.gamma, [1.0, 2.0])

    def test_map_contrast_to_linear_width_when_linear_width_is_absent(self):
        """Legacy contrast should map to reciprocal linear width."""
        image = DataArray(
            np.asarray([[[0, 1]], [[1, 2]]], dtype=float),
            dims=("c", "y", "x"),
            coords={"c": ["marker_a", "marker_b"], "y": [0], "x": [0, 1]},
        )

        ctransform = ColorTransform(
            image=image,
            ctransform="asinh",
            ctransform_kwargs={"contrast": 4},
        )

        assert ctransform.ctransform_kwargs["linear_width"] == pytest.approx(
            0.25
        )
        assert "contrast" not in ctransform.ctransform_kwargs

    def test_preserve_linear_width_when_contrast_is_also_provided(self):
        """Explicit linear width should take precedence over contrast."""
        image = DataArray(
            np.asarray([[[0, 1]], [[1, 2]]], dtype=float),
            dims=("c", "y", "x"),
            coords={"c": ["marker_a", "marker_b"], "y": [0], "x": [0, 1]},
        )

        ctransform = ColorTransform(
            image=image,
            ctransform="asinh",
            ctransform_kwargs={"linear_width": 2.0, "contrast": 4},
        )

        assert ctransform.ctransform_kwargs["linear_width"] == 2.0
