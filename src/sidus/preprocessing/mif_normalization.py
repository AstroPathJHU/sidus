"""
normalizations methods for mIF datasets
"""

from typing import Union

import numpy as np
import pandas as pd
import scanpy as sc
from sklearn.preprocessing import StandardScaler

from ..logging import sidus_logger
from ..tools._math import relative_error


def map_phenotypes_to_columns(sdata, table_name=None, mapping_source=None):
    """
    Map phenotypes to columns in the adata object.

    Args:
        adata: AnnData object containing the data.
        phenotype_col: Column name in adata.obs containing phenotypes.
        prefix: Prefix for the new columns.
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
        inverted_keys = {
            v: k for k, v in adata.uns["astropath_keys"]["ptype_values"].items()
        }
        adata.obs["phenotype"] = adata.obs["ptype"].map(inverted_keys)
    elif "ptype" in adata.obs.columns and "phenotype" in adata.obs.columns:
        raise ValueError(
            "Both 'ptype' and 'phenotype' columns found in adata.obs. "
            "Please specify which one to use for mapping with "
            "`mapping_source`."
        )
    else:
        raise ValueError(
            "Neither 'ptype' nor 'phenotype' columns found in adata.obs."
        )
    #
    dummies = pd.get_dummies(adata.obs["phenotype"], dtype=int)
    adata.obs = adata.obs.drop(columns=dummies.columns, errors="ignore").join(
        dummies
    )
    #
    adata.obs["exprphenotype"] = adata.obs["exprphenotype"].astype(int)
    for key, val in adata.uns["astropath_keys"]["expr_bitvalues"].items():
        adata.obs[key] = ((adata.obs["exprphenotype"] & val) == val).astype(int)


class NoiseShiftBase:
    """
    Class for performing noise shift correction on mIF data.
    """

    def __init__(
        self,
        sdata,
        table_name: str,
        layer: str = None,
        var_name: str = None,
        targets: Union[str, list[str]] = None,
        sample_key: str = "sampleid",
        theta: float = 1e-3,
        data_minimum: float = -2.0,
        denoise: bool = True,
        align: bool = True,
        scale_markers: bool = True,
        scale_markers_method: str = "noise_shift",
        inplace: bool = True,
        key_added: str = None,
    ):
        """
        Initialize the NoiseShiftCorrection class.

        Args:
            sdata: The AnnData object containing the data.
            table_name: The name of the table to process.
            sample_key: The key to use for selecting samples.
            targets: The target columns for correction.
            theta: Small value to avoid log(0) errors.
        """
        self.adata = sdata[table_name]
        if layer is None:
            self._x_all = self.adata.X.copy()
        else:
            self._x_all = self.adata.layers[layer].copy()
        self._data_minimum = data_minimum
        self._validate_targets_input(var_name, targets)
        self._extract_init_data(sample_key)
        self.theta = theta
        self.inplace = inplace
        self.key_added = key_added
        self._options = {
            "denoise": denoise,
            "align": align,
            "scale_markers": scale_markers,
            "scale_markers_method": scale_markers_method,
        }
        self._max_iter = 1000

    @property
    def key_id(self):
        """
        Key identifier for storing results in adata.uns.
        """
        return f"{self.key_added}_" if self.key_added is not None else ""

    @property
    def sample_alignment_key(self):
        """
        Key for storing sample alignment results in adata.uns.
        """
        return f"{self.key_id}sample_alignment"

    @property
    def sample_denoising_key(self):
        """
        Key for storing sample denoising results in adata.uns.
        """
        return f"{self.key_id}sample_denoising"

    def _validate_targets_input(self, var_name, targets):
        if var_name is not None:
            if var_name not in self.adata.var.columns:
                raise ValueError(
                    "var_name provided but not found in adata.var columns."
                )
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
            raise ValueError("Targets must be a string or list.")
        #
        if not set(targets).issubset(self.adata.obs.columns.tolist()):
            raise ValueError(
                "Targets must have boolean columns in adata.obs for (+/-). "
                "Missing targets: "
                f"{set(targets).difference(self.adata.obs.columns.tolist())}."
            )
        #
        if not set(targets).issubset(var_names.tolist()):
            raise ValueError(
                "Targets must be a subset of the markers in the data. "
                "Missing targets: "
                f"{set(targets).difference(var_names.tolist())}."
            )
        #
        target_indices = self.adata.var.index.get_indexer(
            self.adata.var.index[var_names.isin(targets)]
        )
        #
        if len(target_indices) != len(targets):
            raise ValueError(
                "Some targets were not found in the data or were duplicated. "
                f"Found {len(target_indices)} out of {len(targets)} targets."
            )
        #
        self._target_idxs = target_indices
        self._targets = targets

    def _extract_init_data(self, sample_key):
        """
        Extract sample information from the AnnData object.

        Args:
            sample_key: The key to use for selecting samples.
            targets: The target columns for correction.

        Returns:
            A DataFrame containing the sample information.
        """
        #
        if sample_key not in self.adata.obs.columns:
            raise ValueError(
                f"Sample key '{sample_key}' not found in adata.obs columns."
            )
        #
        sampleids = self.adata.obs[sample_key].values
        self._unique_samples, self._sample_idx = np.unique(
            sampleids, return_inverse=True
        )

    def _update_target_vectors(self, target, target_index):
        #
        _x = np.ravel(self._x_all[:, target_index])
        is_negative = (self.adata.obs.loc[:, target] == 0).to_numpy()
        is_valid = _x > self._data_minimum
        is_valid_negative = is_negative & is_valid
        _neg_sample_idx = self._sample_idx[is_valid_negative]
        #
        n_j = np.bincount(
            _neg_sample_idx, minlength=len(self._unique_samples)
        ).astype(np.float64)
        #
        return _x, n_j, _neg_sample_idx, is_valid_negative, is_negative

    @staticmethod
    def _update_posterior(data, mu_g, sigma_j2, sigma_g2):
        # Compute posterior mean and variance
        inv_j = 1.0 / sigma_j2
        inv_g = 1.0 / sigma_g2
        #
        denom_post = inv_j + inv_g
        # var_post = np.where(is_negative, 1.0 / denom_post, 0.0)
        var_post = 1.0 / denom_post
        #
        mu_post = (data * inv_j + mu_g * inv_g) * var_post
        #
        return mu_post, var_post

    @staticmethod
    def _update_variance(data, mu_post, var_post, return_mean=True):
        #
        sigma = data**2 - (2 * mu_post * data) + mu_post**2 + var_post
        #
        if return_mean:
            return np.mean(sigma)
        return sigma

    def _test_convergence(self, j_prev, j, g_prev, g):
        # Check for convergence
        mu_j_err = np.max(relative_error(j_prev, j))
        mu_g_err = np.max(relative_error(g_prev, g))
        #
        sidus_logger.debug(
            " errors: latent - %.8f, reference - %.8f", mu_j_err, mu_g_err
        )
        #
        return max(mu_j_err, mu_g_err) < self.theta


class DenoiseCorrection(NoiseShiftBase):
    """
    Class for performing noise shift correction on mIF data.
    """

    def _get_sample_data(self, _x_neg, n_j, _neg_sample_idx):
        """
        Get data for a specific sample.
        """
        mu_w = np.bincount(_neg_sample_idx, weights=_x_neg) / n_j
        sigma_w2 = np.var(_x_neg - mu_w[_neg_sample_idx])
        sigma_j2 = (
            np.bincount(
                _neg_sample_idx, weights=(_x_neg - mu_w[_neg_sample_idx]) ** 2
            )
            / n_j
        )

        return mu_w, sigma_j2, sigma_w2

    def _compute_sample_shift(
        self, _x_neg, _neg_sample_idx, n_j, mu_w, sigma_j2, sigma_w2
    ):
        """
        Compute shift for a specific sample.
        """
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
            mu_w = np.bincount(_neg_sample_idx, weights=mu_post) / n_j
            sigma_w2 = self._update_variance(
                mu_w[_neg_sample_idx], mu_post, var_post
            )
            #
            sigma_j2 = self._update_variance(
                mu_post, _x_neg, var_post, return_mean=False
            )
            sigma_j2 = np.bincount(_neg_sample_idx, weights=sigma_j2) / n_j
            #
            if self._test_convergence(
                sigma_j2_prev, sigma_j2, sigma_w2_prev, sigma_w2
            ):
                break
        #
        return mu_w, sigma_j2, sigma_w2

    def _derive_denoise_shift(self, _x, is_negative, mu_w, sigma_j2, sigma_w2):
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

    # pylint:disable = inconsistent-return-statements
    def denoise_samples(self, _x, _x_neg, n_j, _neg_sample_idx, is_negative):
        """
        Compute noise correction for the data and apply it if specified.
        """
        mu_w, sigma_j2, sigma_w2 = self._get_sample_data(
            _x_neg, n_j, _neg_sample_idx
        )
        mu_w, sigma_j2, sigma_w2 = self._compute_sample_shift(
            _x_neg, _neg_sample_idx, n_j, mu_w, sigma_j2, sigma_w2
        )
        _x = self._derive_denoise_shift(
            _x, is_negative, mu_w, sigma_j2, sigma_w2
        )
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
    """
    Class for performing noise shift correction on mIF data.
    """

    def _update_global(self, data, var_post=None):
        mu_g = np.mean(data)
        if var_post is None:
            sigma_g2 = np.mean((data - mu_g) ** 2)
        else:
            sigma_g2 = self._update_variance(data, mu_g, var_post)
        return mu_g, sigma_g2

    def _update_sample(
        self, data, n_j, _neg_sample_idx, mu_post=None, var_post=None
    ):
        #
        if var_post is None:
            mu_j = np.bincount(_neg_sample_idx, weights=data) / n_j
            sigma_j2 = (
                np.bincount(
                    _neg_sample_idx, weights=(data - mu_j[_neg_sample_idx]) ** 2
                )
                / n_j
            )
        else:
            mu_j = np.bincount(_neg_sample_idx, weights=mu_post) / n_j
            sigma_j2 = self._update_variance(
                mu_post, data, var_post, return_mean=False
            )
            sigma_j2 = np.bincount(_neg_sample_idx, weights=sigma_j2) / n_j
        #
        return mu_j, sigma_j2

    def _derive_sample_alignment_shift(
        self, _x_neg, mu2_j, n_j, _neg_sample_idx
    ):
        #
        mu_j_original = np.bincount(_neg_sample_idx, weights=_x_neg) / n_j
        #
        # w_j = sigma2_g2 / (sigma2_g2 + sigma2_j2)
        # delta = (1-w_j) * (mu2_g-mu_j_original)
        #
        return mu2_j - mu_j_original

    def compute_sample_alignment(self, _x, _x_neg, n_j, _neg_sample_idx):
        """
        Compute noise correction for the data and apply it.
        """
        mu2_g, sigma2_g2 = self._update_global(_x_neg)
        mu2_j, sigma2_j2 = self._update_sample(_x_neg, n_j, _neg_sample_idx)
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
            mu2_g, sigma2_g2 = self._update_global(mu_post, var_post)
            mu2_j, sigma2_j2 = self._update_sample(
                _x_neg, n_j, _neg_sample_idx, mu_post, var_post
            )
            #
            if self._test_convergence(mu2_j_prev, mu2_j, mu2_g_prev, mu2_g):
                break
        #
        delta = self._derive_sample_alignment_shift(
            _x_neg, mu2_j, n_j, _neg_sample_idx
        )
        align_factors = {
            "global_mean": mu2_g,
            "global_variance": sigma2_g2,
            "sample_means": mu2_j,
            "sample_variances": sigma2_j2,
            "delta": delta,
            "noise_mean": np.mean(mu_post),
            "noise_variance": np.var(mu_post),
        }
        #
        _x += delta[self._sample_idx]
        #
        return _x, align_factors


class MarkersStandardization(NoiseShiftBase):
    """
    Class for standardizing markers in mIF data.
    """

    def _alignment_data(self, alignment_data=None):
        if alignment_data:
            return alignment_data
        if self.sample_alignment_key not in self.adata.uns:
            raise ValueError(
                "Sample alignment data not found in adata.uns. "
                "Please run noise shift correction with alignment "
                "or denoising with one sample "
                "before scaling markers using 'noise_shift' method."
            )
        return self.adata.uns[self.sample_alignment_key]

    def _aligned_means(self, alignment_data):
        """
        Get the means of the markers from sample alignment.
        """
        _means = np.array([v["noise_mean"] for v in alignment_data.values()])
        out_means = np.zeros(self.adata.X.shape[1])
        out_means[self._target_idxs] = _means
        return out_means

    def _aligned_stdevs(self, alignment_data):
        """
        Get the standard deviations of the markers from sample alignment.
        """
        _stdevs = np.sqrt(
            np.array([v["noise_variance"] for v in alignment_data.values()])
        )
        out_stdevs = np.ones(self.adata.X.shape[1])
        out_stdevs[self._target_idxs] = _stdevs
        return out_stdevs

    def noise_shift_standard_scalar(self, alignment_data=None):
        """
        Apply standardization with values from the noise alignment to the data.
        """
        alignment_data = self._alignment_data(alignment_data)
        return (
            self._x_all - self._aligned_means(alignment_data)
        ) / self._aligned_stdevs(alignment_data)

    def standard_scalar(self):
        """
        Standardize markers in the AnnData object.

        Args:
            adata: The AnnData object containing the data.

        Returns:
            The standardized data.
        """
        scaler = StandardScaler()
        return scaler.fit_transform(self._x_all)

    def scale_markers(self, alignment_data):
        """
        Scale markers in the AnnData object based on the specified method.

        Returns:
            The scaled data.
        """
        method = self._options["scale_markers_method"]
        if method == "noise_shift":
            sidus_logger.info("Applying noise shift standardization.")
            return self.noise_shift_standard_scalar(alignment_data)
        if method == "standard":
            sidus_logger.info("Applying standard scaling.")
            return self.standard_scalar()
        raise ValueError(
            f"Unknown scaling method: {method}. "
            "Supported methods are 'noise_shift' and 'standard'."
        )


class NoiseShiftCorrection(
    DenoiseCorrection, SampleAlignment, MarkersStandardization
):
    """
    Class for performing noise shift correction on mIF data.
    """

    def _compute_target_shift(self, target, target_index):
        """
        Compute noise correction for a specific target.
        """
        #
        sidus_logger.info(
            "Processing target: %s - index: %d", target, target_index
        )
        #
        _x, n_j, _neg_sample_idx, is_valid_negative, is_negative = (
            self._update_target_vectors(target, target_index)
        )
        #
        if np.sum(is_valid_negative) < 2:
            sidus_logger.warning(
                "Not enough negative cells found for target %s. "
                "Skipping noise correction.",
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
        if self._options["align"] and len(self._unique_samples) > 1:
            sidus_logger.info("Applying sample alignment method.")
            _x, align_factors = self.compute_sample_alignment(
                _x, _x[is_valid_negative], n_j, _neg_sample_idx
            )
        #
        sidus_logger.info("Finished processing target: %s", target)
        #
        return _x, denoise_factors, align_factors

    # pylint:disable = inconsistent-return-statements
    def compute_noise_correction(self):
        """
        Compute noise correction for the data and apply it if specified.
        """
        denoise_factors_all = {}
        align_factors_all = {}
        #
        if self._options["denoise"] or self._options["align"]:
            for target, target_index in zip(self._targets, self._target_idxs):
                _x, denoise_factors, align_factors = self._compute_target_shift(
                    target, target_index
                )
                denoise_factors_all[target] = denoise_factors
                align_factors_all[target] = align_factors
                self._x_all[:, target_index] = _x
        #
        if self._options["scale_markers"]:
            if self._options["align"] and len(self._unique_samples) > 1:
                self._x_all = self.scale_markers(align_factors_all)
            elif self._options["denoise"]:
                self._x_all = self.scale_markers(denoise_factors_all)
            else:
                self._x_all = self.scale_markers(None)
        #
        if not self.inplace:
            return self._x_all, denoise_factors_all, align_factors_all
        #
        if self._options["denoise"]:
            self.adata.uns[self.sample_denoising_key] = denoise_factors_all
        if self._options["align"]:
            self.adata.uns[self.sample_alignment_key] = align_factors_all
        #
        if self.key_added is not None:
            self.adata.layers[self.key_added] = self._x_all
        else:
            self.adata.X = self._x_all


def compute_noise_shift_correction(
    sdata,
    table_name: str,
    layer: str = None,
    var_name: str = None,
    targets: Union[str, list[str]] = None,
    sample_key: str = "sampleid",
    theta: float = 1e-3,
    data_minimum: float = -2.0,
    denoise: bool = True,
    align: bool = True,
    inplace: bool = True,
    scale_markers: bool = True,
    scale_markers_method: str = "noise_shift",
    key_added: str = None,
):
    """
    Compute noise shift correction for mIF data.

    Args:
        sdata: The AnnData object containing the data.
        table_name: The name of the table to process.
        sample_key: The key to use for selecting samples.
        targets: The target columns for correction.
        theta: Error threshold for exiting EM algorithm.
        data_minimum: Minimum value to consider a data point valid.
        denoise: Whether to apply the denoising step.
        align: Whether to apply the sample alignment step.
        inplace: Whether to modify the original AnnData object or return a new
            one.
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
        data_minimum=data_minimum,
        denoise=denoise,
        align=align,
        scale_markers=scale_markers,
        scale_markers_method=scale_markers_method,
        inplace=inplace,
        key_added=key_added,
    )
    return noise_correction.compute_noise_correction()


def normalize_and_scale_mif(
    sdata,
    table_name,
    epsilon=0.01,
    denoise=True,
    align_samples=True,
    scale_markers=True,
    **kwargs,
):
    """
    Preprocess the mIF data by applying log transformation and scaling.

    """
    adata = sdata[table_name]
    sc.pp.filter_cells(adata, min_counts=0)
    adata.layers["counts"] = adata.X.copy()
    adata.X = np.log10(adata.X + epsilon)
    adata.layers["log10"] = adata.X.copy()
    if denoise or align_samples or scale_markers:
        # Apply noise shift correction if specified
        compute_noise_shift_correction(
            sdata=sdata,
            table_name=table_name,
            denoise=denoise,
            align=align_samples,
            scale_markers=scale_markers,
            **kwargs,
        )
