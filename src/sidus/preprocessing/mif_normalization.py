"""normalizations methods for mIF datasets."""

from collections.abc import Sequence

import numpy as np
import pandas as pd
import scanpy as sc
from sklearn.preprocessing import StandardScaler
from spatialdata import SpatialData

from sidus.logging import sidus_logger
from sidus.utils._math import relative_error


def map_phenotypes_to_columns(
    sdata: SpatialData, table_name: str | None = None, mapping_source: str | None = None
) -> None:
    """Map phenotypes to columns in the adata object.

    This function maps either "phenotype" to "ptype" or "ptype" to "phenotype"
    to make them available as columns in adata.obs. It then creates one-hot
    encoded columns (0,1 for -/+) for phenotypes and expression marker
    phenotypes.

    Marker expressions denoted in the "phenotype" column describe cell types
    and are treated as categorical variables. Expression marker phenotypes
    are denoted in the "exprphenotype" column as bit values. These are markers
    that are expressed on multiple cell types (e.g. "PD1" and "PDL1"). The
    designation between these types are made during preprocessing of the data
    in the AstroPath pipeline.

    The corresponding mappings are stored in adata.uns["astropath_keys"] when
    data is loaded.

    Args:
        sdata: The SpatialData object containing the data.
        table_name: The name of the table to process.
        mapping_source: The source of the mapping, either
            "phenotype" or "ptype". This should be a column in adata.obs
            that contains the phenotype information the other variable
            ("phenotype" or "ptype") will be created by mapping the values
            to this column.
    """
    adata = sdata[table_name]
    if mapping_source == "phenotype" or (
        "ptype" not in adata.obs.columns and "phenotype" in adata.obs.columns
    ):
        adata.obs["ptype"] = adata.obs["phenotype"].map(
            adata.uns["astropath_keys"]["ptype_values"]
        )
    elif mapping_source == "ptype" or (
        "ptype" in adata.obs.columns and "phenotype" not in adata.obs.columns
    ):
        inverted_keys = {v: k for k, v in adata.uns["astropath_keys"]["ptype_values"].items()}
        adata.obs["phenotype"] = adata.obs["ptype"].map(inverted_keys)
    else:
        if "ptype" in adata.obs.columns and "phenotype" in adata.obs.columns:
            msg = (
                "Both 'ptype' and 'phenotype' columns found in adata.obs. "
                "Please specify which one to use for mapping with "
                "`mapping_source`."
            )
        else:
            msg = "Neither 'ptype' nor 'phenotype' columns found in adata.obs."
        raise ValueError(msg)
    #
    dummies = pd.get_dummies(adata.obs["phenotype"], dtype=int)
    adata.obs = adata.obs.drop(columns=dummies.columns, errors="ignore").join(dummies)
    #
    adata.obs["exprphenotype"] = adata.obs["exprphenotype"].astype(int)
    for key, val in adata.uns["astropath_keys"]["expr_bitvalues"].items():
        adata.obs[key] = ((adata.obs["exprphenotype"] & val) == val).astype(int)


class NoiseShiftBase:
    """Class for performing noise shift correction on mIF data.

    Args:
        sdata: The AnnData object containing the data.
        table_name: The name of the table to process.
        sample_key: The key to use for selecting samples.
        targets: The target columns for correction.
        theta: Small value to avoid log(0) errors.
    """

    def __init__(
        self,
        sdata: SpatialData,
        table_name: str,
        layer: str | None = None,
        var_name: str | None = None,
        targets: str | Sequence[str] | None = None,
        sample_key: str = "sampleid",
        theta: float = 0.01,
        epsilon: float = -2.0,
        *,
        denoise: bool = True,
        align_samples: bool = True,
        scale_markers: bool = True,
        scale_markers_method: str = "noise_shift",
        inplace: bool = True,
        key_added: str | None = None,
    ) -> None:

        self.adata = sdata[table_name]
        if layer is None:
            self._x_all = self.adata.X.copy()
        else:
            self._x_all = self.adata.layers[layer].copy()
        self._epsilon = epsilon
        self._validate_targets_input(var_name, targets)
        self._extract_init_data(sample_key)
        self.theta = theta
        self.inplace = inplace
        self.key_added = key_added
        self._options = {
            "denoise": denoise,
            "align_samples": align_samples,
            "scale_markers": scale_markers,
            "scale_markers_method": scale_markers_method,
        }
        self._max_iter = 1000

    @property
    def key_id(self) -> str:
        """Key identifier for storing results in adata.uns."""
        return f"{self.key_added}_" if self.key_added is not None else ""

    @property
    def shift_factors_key(self) -> str:
        """Key for storing shift factors results in adata.uns."""
        return f"{self.key_id}shift_factors"

    def _validate_targets_input(
        self, var_name: str | None, targets: str | Sequence[str] | None
    ) -> None:
        if var_name is not None:
            if var_name not in self.adata.var.columns:
                msg = "var_name provided but not found in adata.var columns."
                raise ValueError(msg)
            var_names = self.adata.var[var_name]
        else:
            var_names = self.adata.var_names
        #
        if targets is None:
            targets = var_names.tolist()
        #
        if isinstance(targets, str):
            targets = [targets]
        #
        if not isinstance(targets, list):
            msg = "Targets must be a string or list."
            raise TypeError(msg)
        #
        if not set(targets).issubset(self.adata.obs.columns.tolist()):
            msg = (
                "Targets must have boolean columns in adata.obs for (+/-). "
                "Missing targets: "
                f"{set(targets).difference(self.adata.obs.columns.tolist())}."
            )
            raise ValueError(msg)
        #
        if not set(targets).issubset(var_names.tolist()):
            msg = (
                "Targets must be a subset of the markers in the data. "
                "Missing targets: "
                f"{set(targets).difference(var_names.tolist())}."
            )
            raise ValueError(msg)
        #
        target_indices = self.adata.var.index.get_indexer(
            self.adata.var.index[var_names.isin(targets)]
        )
        #
        if len(target_indices) != len(targets):
            msg = (
                "Some targets were not found in the data or were duplicated. "
                f"Found {len(target_indices)} out of {len(targets)} targets."
            )
            raise ValueError(msg)
        #
        self._target_idxs = target_indices
        self._targets = targets

    def _extract_init_data(self, sample_key: str) -> None:
        """Extract sample information from the AnnData object.

        Args:
            sample_key: The key to use for selecting samples.
            targets: The target columns for correction.

        Returns:
            A DataFrame containing the sample information.
        """
        #
        if sample_key not in self.adata.obs.columns:
            msg = f"Sample key '{sample_key}' not found in adata.obs columns."
            raise ValueError(msg)
        #
        sampleids = self.adata.obs[sample_key].to_numpy()
        self._unique_samples, self._sample_idx = np.unique(sampleids, return_inverse=True)
        self._n_groups = len(self._unique_samples)

    def _update_target_vectors(
        self, target: str, target_index: int
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        #
        _x = np.ravel(self._x_all[:, target_index])
        is_negative = (self.adata.obs.loc[:, target] == 0).to_numpy()
        is_valid = _x > self._epsilon
        is_valid_negative = is_negative & is_valid
        _neg_sample_idx = self._sample_idx[is_valid_negative]
        #
        n_j = np.bincount(_neg_sample_idx, minlength=len(self._unique_samples)).astype(
            np.float64
        )
        #
        return _x, n_j, _neg_sample_idx, is_valid_negative, is_negative

    @staticmethod
    def _update_posterior(
        data: np.ndarray, mu_g: np.ndarray, sigma_j2: np.ndarray, sigma_g2: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        # Compute posterior mean and variance
        inv_j = 1.0 / sigma_j2
        inv_g = 1.0 / sigma_g2
        #
        var_post = 1.0 / (inv_j + inv_g)
        #
        mu_post = (data * inv_j + mu_g * inv_g) * var_post
        #
        return mu_post, var_post

    @staticmethod
    def _update_variance(
        data: np.ndarray,
        mu_post: np.ndarray,
        var_post: np.ndarray,
        *,
        return_mean: bool = True,
    ) -> np.ndarray | float:
        #
        sigma = data**2 - (2 * mu_post * data) + mu_post**2 + var_post
        #
        if return_mean:
            return np.mean(sigma)
        return sigma

    def _test_convergence(
        self, j_prev: np.ndarray, j: np.ndarray, g_prev: np.ndarray, g: np.ndarray
    ) -> bool:
        # Check for convergence
        mu_j_err = np.max(relative_error(j_prev, j))
        mu_g_err = np.max(relative_error(g_prev, g))
        #
        sidus_logger.debug(" errors: latent - %.8f, reference - %.8f", mu_j_err, mu_g_err)
        #
        return max(mu_j_err, mu_g_err) < self.theta


class DenoiseCorrection(NoiseShiftBase):
    """Class for performing noise shift correction on mIF data."""

    def _get_sample_data(
        self, _x_neg: np.ndarray, n_j: np.ndarray, _neg_sample_idx: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Get data for a specific sample."""
        mu_w = np.bincount(_neg_sample_idx, weights=_x_neg) / n_j
        sigma_w2 = np.var(_x_neg - mu_w[_neg_sample_idx])
        sigma_j2 = (
            np.bincount(_neg_sample_idx, weights=(_x_neg - mu_w[_neg_sample_idx]) ** 2) / n_j
        )

        return mu_w, sigma_j2, sigma_w2

    def _compute_sample_shift(
        self,
        _x_neg: np.ndarray,
        _neg_sample_idx: np.ndarray,
        n_j: np.ndarray,
        mu_w: np.ndarray,
        sigma_j2: np.ndarray,
        sigma_w2: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Compute shift for a specific sample."""
        sx2 = np.bincount(_neg_sample_idx, weights=_x_neg * _x_neg, minlength=self._n_groups)
        total_n_j = n_j.sum()
        #
        for _ in range(self._max_iter):
            #
            sigma_j2_prev = sigma_j2.copy()
            sigma_w2_prev = sigma_w2.copy()
            #
            mu_post, var_post = self._update_posterior(
                _x_neg,
                mu_w[_neg_sample_idx],
                sigma_j2[_neg_sample_idx],
                sigma_w2,
            )
            #
            s1 = np.bincount(_neg_sample_idx, weights=mu_post)
            s2 = np.bincount(_neg_sample_idx, weights=mu_post * mu_post)
            vsum = np.bincount(_neg_sample_idx, weights=var_post)
            #
            mu_w = s1 / n_j
            sigma_w2 = (s2 - (s1 * s1) / n_j + vsum).sum() / total_n_j
            #
            sxm = np.bincount(_neg_sample_idx, weights=mu_post * _x_neg)
            sigma_j2 = (sx2 - 2.0 * sxm + s2 + vsum) / n_j
            #
            if self._test_convergence(sigma_j2_prev, sigma_j2, sigma_w2_prev, sigma_w2):
                break
        #
        return mu_w, sigma_j2, sigma_w2

    def _derive_denoise_shift(
        self,
        _x: np.ndarray,
        is_negative: np.ndarray,
        mu_w: np.ndarray,
        sigma_j2: np.ndarray,
        sigma_w2: np.ndarray,
    ) -> np.ndarray:
        #
        _x_neg = _x[is_negative]
        _neg_sample_idx = self._sample_idx[is_negative]
        #
        mu_post, _ = self._update_posterior(
            _x_neg, mu_w[_neg_sample_idx], sigma_j2[_neg_sample_idx], sigma_w2
        )
        #
        _x[is_negative] = mu_post
        #
        return _x

    def denoise_samples(
        self,
        _x: np.ndarray,
        _x_neg: np.ndarray,
        n_j: np.ndarray,
        _neg_sample_idx: np.ndarray,
        is_negative: np.ndarray,
    ) -> tuple[np.ndarray, dict[str, float]]:
        """Compute noise correction for the data and apply it if specified."""
        mu_w, sigma_j2, sigma_w2 = self._get_sample_data(_x_neg, n_j, _neg_sample_idx)
        mu_w, sigma_j2, sigma_w2 = self._compute_sample_shift(
            _x_neg, _neg_sample_idx, n_j, mu_w, sigma_j2, sigma_w2
        )
        _x = self._derive_denoise_shift(_x, is_negative, mu_w, sigma_j2, sigma_w2)
        #
        denoise_factors = {
            "sample_means": mu_w,
            "global_variance": sigma_w2,
            "sample_variances": sigma_j2,
            "noise_mean": np.mean(_x[is_negative]),
            "noise_variance": np.var(_x[is_negative]),
        }
        #
        return _x, denoise_factors


class SampleAlignment(NoiseShiftBase):
    """Class for performing noise shift correction on mIF data."""

    def _update_global(self, data: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        mu_g = np.mean(data)
        sigma_g2 = np.mean((data - mu_g) ** 2)
        return mu_g, sigma_g2

    def _update_sample(
        self, data: np.ndarray, n_j: np.ndarray, _neg_sample_idx: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        #
        mu_j = np.bincount(_neg_sample_idx, weights=data) / n_j
        sigma_j2 = (
            np.bincount(_neg_sample_idx, weights=(data - mu_j[_neg_sample_idx]) ** 2) / n_j
        )
        #
        return mu_j, sigma_j2

    def _derive_sample_alignment_shift(
        self,
        _x_neg: np.ndarray,
        mu2_j: np.ndarray,
        n_j: np.ndarray,
        _neg_sample_idx: np.ndarray,
    ) -> np.ndarray:
        #
        mu_j_original = np.bincount(_neg_sample_idx, weights=_x_neg) / n_j
        #
        # w_j = sigma2_g2 / (sigma2_g2 + sigma2_j2) noqa: ERA001
        # delta = (1-w_j) * (mu2_g-mu_j_original) noqa: ERA001
        #
        return mu2_j - mu_j_original

    def compute_sample_alignment(
        self,
        _x: np.ndarray,
        _x_neg: np.ndarray,
        n_j: np.ndarray,
        _neg_sample_idx: np.ndarray,
        is_negative: np.ndarray,
    ) -> tuple[np.ndarray, dict[str, float]]:
        """Compute noise correction for the data and apply it."""
        mu2_g, sigma2_g2 = self._update_global(_x_neg)
        mu2_j, sigma2_j2 = self._update_sample(_x_neg, n_j, _neg_sample_idx)
        total_n_j = n_j.sum()
        sx2 = np.bincount(_neg_sample_idx, weights=_x_neg * _x_neg)
        #
        for _ in range(self._max_iter):
            #
            mu2_j_prev = mu2_j.copy()
            mu2_g_prev = mu2_g.copy()
            #
            mu_post, var_post = self._update_posterior(
                _x_neg, mu2_g, sigma2_j2[_neg_sample_idx], sigma2_g2
            )
            #
            s1 = np.bincount(_neg_sample_idx, weights=mu_post)
            s1_total = s1.sum()
            s2 = np.bincount(_neg_sample_idx, weights=mu_post * mu_post)
            sxm = np.bincount(_neg_sample_idx, weights=mu_post * _x_neg)
            vsum = np.bincount(_neg_sample_idx, weights=var_post)
            #
            mu2_g = s1_total / total_n_j
            sigma2_g2 = (s2.sum() - (s1_total * s1_total) / total_n_j + vsum.sum()) / total_n_j
            #
            mu2_j = s1 / n_j
            sigma2_j2 = (sx2 - 2.0 * sxm + s2 + vsum) / n_j
            #
            if self._test_convergence(mu2_j_prev, mu2_j, mu2_g_prev, mu2_g):
                break
        #
        delta = self._derive_sample_alignment_shift(_x_neg, mu2_j, n_j, _neg_sample_idx)
        _x += delta[self._sample_idx]
        #
        align_factors = {
            "global_mean": mu2_g,
            "global_variance": sigma2_g2,
            "sample_means": mu2_j,
            "sample_variances": sigma2_j2,
            "delta": delta,
            "noise_mean": np.mean(_x[is_negative]),
            "noise_variance": np.var(_x[is_negative]),
        }
        #
        return _x, align_factors


class MarkersStandardization(NoiseShiftBase):
    """Class for standardizing markers in mIF data."""

    def noise_shift_standard_scalar(self) -> tuple[np.ndarray, dict[str, float]]:
        """Apply standardization with values from the noise alignment.

        Note precision is lost vs the single pass computations from denoising
        and alignment at ~1e-6.
        """
        is_negative = np.zeros(self._x_all.shape, dtype=bool)
        is_negative_temp = (self.adata.obs.loc[:, self._targets] == 0).to_numpy()
        is_negative[:, self._target_idxs] = is_negative_temp
        is_valid_negative = is_negative & (self._x_all > self._epsilon)
        #
        neg_marker_counts = np.sum(is_valid_negative, axis=0)
        x_neg = self._x_all * is_valid_negative
        #
        mu = np.sum(x_neg, axis=0) / neg_marker_counts
        sigma = np.sqrt(np.sum((x_neg - mu) ** 2, axis=0) / neg_marker_counts)
        #
        scale_factors = {
            "means": mu,
            "std_devs": sigma,
        }
        #
        return (self._x_all - mu) / sigma, scale_factors

    def standard_scalar(self) -> tuple[np.ndarray, None]:
        """Standardize markers in the AnnData object.

        Args:
            adata: The AnnData object containing the data.

        Returns:
            The standardized data.
        """
        scaler = StandardScaler()
        return scaler.fit_transform(self._x_all), None

    def scale_markers(self) -> tuple[np.ndarray, dict[str, float] | None]:
        """Scale markers in the AnnData object based on the specified method.

        Returns:
            The scaled data.
        """
        method = self._options["scale_markers_method"]
        if method == "noise_shift":
            sidus_logger.info("Applying noise shift standardization.")
            return self.noise_shift_standard_scalar()
        if method == "standard":
            sidus_logger.info("Applying standard scaling.")
            return self.standard_scalar()
        msg = (
            f"Unknown scaling method: {method}. Supported "
            "methods are 'noise_shift' and 'standard'."
        )
        raise ValueError(msg)


class NoiseShiftCorrection(DenoiseCorrection, SampleAlignment, MarkersStandardization):
    """Class for performing noise shift correction on mIF data."""

    MIN_NEGATIVE_CELLS = 2

    def _compute_target_shift(
        self, target: str, target_index: int
    ) -> tuple[np.ndarray, dict[str, float] | None, dict[str, float] | None]:
        """Compute noise correction for a specific target."""
        #
        sidus_logger.info("Processing target: %s - index: %d", target, target_index)
        #
        _x, n_j, _neg_sample_idx, is_valid_negative, is_negative = self._update_target_vectors(
            target, target_index
        )
        #
        if np.sum(is_valid_negative) < self.MIN_NEGATIVE_CELLS:
            sidus_logger.warning(
                "Not enough negative cells found for target %s. Skipping noise correction.",
                target,
            )
            return _x, None, None
        #
        denoise_factors = None
        align_factors = None
        #
        if self._options["denoise"]:
            sidus_logger.info("Applying denoising method.")
            _x, denoise_factors = self.denoise_samples(
                _x, _x[is_valid_negative], n_j, _neg_sample_idx, is_negative
            )
        #
        if self._options["align_samples"] and len(self._unique_samples) > 1:
            sidus_logger.info("Applying sample alignment method.")
            _x, align_factors = self.compute_sample_alignment(
                _x, _x[is_valid_negative], n_j, _neg_sample_idx, is_negative
            )
        #
        sidus_logger.info("Finished processing target: %s", target)
        #
        return _x, denoise_factors, align_factors

    def _get_shift_factor_dict(
        self,
        denoise_factors_all: dict[str, dict[str, float] | None],
        align_factors_all: dict[str, dict[str, float] | None],
        scale_factors: dict[str, float] | None,
    ) -> dict[str, object]:
        return {
            "denoise": self._options["denoise"],
            "align_samples": self._options["align_samples"],
            "scale_markers": self._options["scale_markers"],
            "scale_markers_method": self._options["scale_markers_method"],
            "epsilon": self._epsilon,
            "theta": self.theta,
            "targets": self._targets,
            "n_samples": self._n_groups,
            "sample_ids": self._unique_samples.tolist(),
            "shift_factors": {
                "sample_denoise": denoise_factors_all,
                "sample_align": align_factors_all,
                "marker_scale": scale_factors,
            },
        }

    # pylint:disable = inconsistent-return-statements
    def compute_noise_correction(self) -> tuple[np.ndarray, dict[str, object]]:  # noqa: RET503
        """Compute noise correction for the data and apply it if specified."""
        denoise_factors_all = {}
        align_factors_all = {}
        scale_factors = None
        #
        if self._options["denoise"] or self._options["align_samples"]:
            for target, target_index in zip(self._targets, self._target_idxs, strict=True):
                _x, denoise_factors, align_factors = self._compute_target_shift(
                    target, target_index
                )
                denoise_factors_all[target] = denoise_factors
                align_factors_all[target] = align_factors
                self._x_all[:, target_index] = _x
        #
        if self._options["scale_markers"]:
            self._x_all, scale_factors = self.scale_markers()
        #
        shift_factors = self._get_shift_factor_dict(
            denoise_factors_all, align_factors_all, scale_factors
        )
        #
        if not self.inplace:
            return self._x_all, shift_factors
        #
        self.adata.uns[self.shift_factors_key] = shift_factors
        #
        if self.key_added is not None:
            self.adata.layers[self.key_added] = self._x_all
        else:
            self.adata.X = self._x_all


def compute_noise_shift_correction(
    sdata: SpatialData,
    table_name: str,
    layer: str | None = None,
    var_name: str | None = None,
    targets: str | Sequence[str] | None = None,
    sample_key: str = "sampleid",
    theta: float = 0.01,
    epsilon: float = -2.0,
    *,
    denoise: bool = True,
    align_samples: bool = True,
    inplace: bool = True,
    scale_markers: bool = True,
    scale_markers_method: str = "noise_shift",
    key_added: str | None = None,
) -> tuple[np.ndarray, dict[str, object]]:
    """Compute noise shift correction for mIF data.

    Args:
        sdata: The AnnData object containing the data.
        table_name: The name of the table to process.
        layer: The layer to use for correction. If None, uses adata.X.
        var_name: The column in adata.var to use for selecting targets. If
            None, uses adata.var_names.
        sample_key: The key to use for selecting samples.
        targets: The target columns for correction.
        theta: Error threshold for exiting EM algorithm.
        epsilon: Minimum value to consider a data point valid.
        denoise: Whether to apply the denoising step.
        align_samples: Whether to apply the sample alignment step.
        inplace: Whether to modify the original AnnData object or return a new
            one.
        scale_markers: Whether to apply marker scaling after correction.
        scale_markers_method: The method to use for marker scaling, either
            "noise_shift" or "standard".
        key_added: Key to store the corrected data in layers.

    Returns:
        The corrected data if inplace is False, otherwise modifies the AnnData
        object.
    """
    noise_correction = NoiseShiftCorrection(
        sdata=sdata,
        table_name=table_name,
        layer=layer,
        var_name=var_name,
        targets=targets,
        sample_key=sample_key,
        theta=theta,
        epsilon=epsilon,
        denoise=denoise,
        align_samples=align_samples,
        scale_markers=scale_markers,
        scale_markers_method=scale_markers_method,
        inplace=inplace,
        key_added=key_added,
    )
    return noise_correction.compute_noise_correction()


def normalize_and_scale_mif(
    sdata: SpatialData,
    table_name: str,
    *,
    map_phenotypes: bool = True,
    mapping_source: str = "ptype",
    filter_cells: bool = True,
    min_counts: int = 0,
    log_transform: bool = True,
    epsilon: float | None = None,
    denoise: bool = True,
    align_samples: bool = True,
    scale_markers: bool = True,
    **kwargs,
) -> tuple[np.ndarray, dict[str, object]]:
    """Preprocess the mIF data by applying log transformation and scaling."""
    if map_phenotypes:
        map_phenotypes_to_columns(
            sdata=sdata, table_name=table_name, mapping_source=mapping_source
        )
    #
    adata = sdata[table_name]
    #
    if filter_cells:
        sc.pp.filter_cells(adata, min_counts=min_counts)
    #
    adata.layers["counts"] = adata.X.copy()
    #
    if log_transform:
        if epsilon is None:
            epsilon = 0.01
        adata.X = np.log10(adata.X + epsilon)
        epsilon = np.log10(epsilon)
        adata.layers["log10"] = adata.X.copy()
    else:
        epsilon = -2.0
    #
    if denoise or align_samples or scale_markers:
        # Apply noise shift correction if specified
        compute_noise_shift_correction(
            sdata=sdata,
            table_name=table_name,
            denoise=denoise,
            align_samples=align_samples,
            scale_markers=scale_markers,
            epsilon=epsilon,
            **kwargs,
        )
