"""Synthetic data generation for testing and demonstration purposes.

This module provides functions to create synthetic
tissue images with realistic cell shapes, textures,
and noise characteristics. The generated images can
be used for benchmarking image analysis algorithms,
training machine learning models, or illustrating
concepts in computational biology.
"""

from collections.abc import Iterable

import numpy as np
from scipy.ndimage import gaussian_filter


def _validate_seed(seed: int | np.random.Generator = 0):
    """Validate and return a random number generator."""
    if isinstance(seed, np.random.Generator):
        return seed
    if isinstance(seed, int):
        return np.random.default_rng(seed)
    msg = (
        "Seed must be an integer or a numpy Generator. "
        f"Got {type(seed).__name__}."
    )
    raise ValueError(msg)


class SyntheticDataGenerator:
    """Class for generating synthetic tissue images."""

    def __init__(
        self,
        shape: tuple[int, int] | None = None,
        seed: int | np.random.Generator = 0,
        edge_buffer: int = 20,
    ):
        if not isinstance(shape, tuple) and shape is None:
            shape = (512, 512)
        self.shape = shape
        self.rng = _validate_seed(seed)
        self._edge_buffer = edge_buffer
        self._buffer_shape = (
            shape[0] - 2 * edge_buffer,
            shape[1] - 2 * edge_buffer,
        )

    @property
    def buffer_area(self) -> float:
        """Calculate the size of the buffer area."""
        return self._buffer_shape[0] * self._buffer_shape[1]

    def _validate_input_list_param(
        self, param: list | float, n: int, name: str
    ) -> list:
        """Validate that a parameter is either a list or a single value."""
        #
        if isinstance(param, str):
            msg = f"{name} cannot be a string."
            raise TypeError(msg)
        #
        if not isinstance(param, Iterable):
            return [param] * n
        #
        param = list(param)
        #
        if len(param) == n:
            return param
        #
        if len(param) == 1:
            return param * n
        #
        msg = (
            f"Length of {name} must match levels or be equal to one. "
            f"Expected {n}, got {len(param)}."
        )
        raise ValueError(msg)


class SyntheticTissueMaskGenerator(SyntheticDataGenerator):
    """Generate synthetic tissue masks."""

    MAX_PCT = 100.0

    def __init__(
        self,
        *args,
        tissue_sigma: float = 20.0,
        tissue_pct: float = 65.0,
        n_regions: int = 1,
        region_sigmas: list | float = 10.0,
        region_pcts: list | float = 90.0,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        #
        self.tissue_sigma = tissue_sigma
        self.tissue_pct = tissue_pct
        self.n_regions = n_regions
        #
        self.region_sigmas = self._validate_input_list_param(
            region_sigmas, n_regions, "region_sigmas"
        )
        self.region_pcts = self._validate_input_list_param(
            region_pcts, n_regions, "region_pcts"
        )
        #
        # equalize region pcts to be relative to the tissue mask
        total_pct = sum(self.region_pcts)
        if total_pct > self.MAX_PCT:
            self.region_pcts = [
                self.MAX_PCT * pct / total_pct for pct in self.region_pcts
            ]
        #
        self._tissue_mask = None
        self._region_mask = None

    @property
    def tissue_mask(self) -> np.ndarray:
        """Generate a synthetic tissue mask."""
        if self._tissue_mask is None:
            tissue_mask = self._generate_mask(
                sigma=self.tissue_sigma, pct=self.tissue_pct
            )
            # add edge buffer
            self._tissue_mask = np.zeros(self.shape, dtype=bool)
            self._tissue_mask[
                self._edge_buffer : -self._edge_buffer,
                self._edge_buffer : -self._edge_buffer,
            ] = tissue_mask
        #
        return self._tissue_mask

    @property
    def region_mask(self) -> np.ndarray:
        """Generate a synthetic region label matrix within the tissue mask."""
        if self._region_mask is None:
            #
            full_region_mask = np.zeros(self._buffer_shape, dtype=np.int32)
            tissue_mask = self.tissue_mask[
                self._edge_buffer : -self._edge_buffer,
                self._edge_buffer : -self._edge_buffer,
            ]
            #
            for i, (sigma, pct) in enumerate(
                zip(self.region_sigmas, self.region_pcts, strict=True)
            ):
                # remove any previously assigned regions to ensure
                # non-overlapping
                tissue_mask = tissue_mask & (full_region_mask == 0)
                # adjust pct so that it reflects the correct pct of the
                # remaining tissue area relative to the original tissue mask
                tissue_pct = pct * self.tissue_mask.sum() / tissue_mask.sum()
                region_mask = self._generate_mask(
                    sigma=sigma, pct=tissue_pct, tissue_mask=tissue_mask
                )
                # label regions starting from 1
                full_region_mask[region_mask] = i + 1
            # add edge buffer
            self._region_mask = np.zeros(self.shape, dtype=np.int32)
            self._region_mask[
                self._edge_buffer : -self._edge_buffer,
                self._edge_buffer : -self._edge_buffer,
            ] = full_region_mask
        #
        return self._region_mask

    def _generate_mask(
        self, sigma: float, pct: float, tissue_mask: np.ndarray = None
    ) -> np.ndarray:
        """Generate a mask and optionally restrict it to an initial mask.

        Can be used to create sub-regions within the tissue mask. Percentages
        should be relative to the tissue region minus the edge buffer
        or just the edge buffer if tissue_mask is None(e.g. to create the
        initial tissue mask).
        """
        # Apply Gaussian filter for realistic texture
        mask = gaussian_filter(
            self.rng.normal(size=self._buffer_shape), sigma=sigma
        )
        #
        # Threshold to create binary mask with specified percentage
        if tissue_mask is not None:
            mask = mask[tissue_mask]
        #
        threshold = np.percentile(mask, np.clip(100 - pct, 0, 100))
        #
        if tissue_mask is not None:
            full_mask = np.zeros(self._buffer_shape, dtype=bool)
            full_mask[tissue_mask] = mask > threshold
        else:
            full_mask = mask > threshold
        #
        return full_mask


class SyntheticTissueImageGenerator(SyntheticTissueMaskGenerator):
    """Render synthetic multi-channel images using a tissue mask as a basis."""

    def __init__(
        self,
        *args,
        n_channels: int = 4,
        channel_sigmas: list | float = 5.0,
        channel_levels: list | float = 0.5,
        channel_regions: list | int = 0,
        noise_std: float = 0.02,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.n_channels = n_channels
        self.channel_sigmas = self._validate_input_list_param(
            channel_sigmas, n_channels, "channel_sigmas"
        )
        self.channel_levels = self._validate_input_list_param(
            channel_levels, n_channels, "channel_levels"
        )
        self.channel_regions = self._validate_input_list_param(
            channel_regions, n_channels, "channel_regions"
        )
        self.noise_std = noise_std
        self._image = None

    def _render_channel(self, channel_idx: int) -> np.ndarray:
        """Render background for a single channel."""
        bg = gaussian_filter(
            self.rng.normal(size=self.shape),
            sigma=self.channel_sigmas[channel_idx],
        )
        # Normalize to [0, 1]
        bg = (bg - bg.min()) / (bg.max() - bg.min() + 1e-8)
        #
        region_id = self.channel_regions[channel_idx]
        region_id = [region_id] if isinstance(region_id, int) else region_id
        #
        if len(region_id) == 1 and region_id[0] == 0:
            tissue_mask = self.tissue_mask
        else:
            tissue_mask = np.isin(self.region_mask, region_id)
        #
        return tissue_mask * (self.channel_levels[channel_idx] * (0.5 + bg))

    @property
    def image(self) -> np.ndarray:
        """Render a synthetic multi-channel image from cell geometry."""
        #
        if self._image is not None:
            return self._image
        #
        img = np.zeros((self.n_channels, *self.shape), dtype=np.float32)
        # Render each channel independently
        for c in range(self.n_channels):
            img[c] = self._render_channel(c)
        # Add noise
        if self.noise_std > 0:
            img += self.rng.normal(0, self.noise_std, size=img.shape).astype(
                np.float32
            )
        # Zero outside tissue and clip
        img *= self.tissue_mask[None, ...]
        img = np.clip(img, 0, 1)
        #
        self._image = img
        #
        return img
