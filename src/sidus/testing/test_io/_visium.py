"""Test I/O factories for Visium data."""

import json
from collections.abc import Sequence
from pathlib import Path

import cv2
import h5py
import numpy as np
import pandas as pd

from sidus.testing._data import Data, VisiumData


def create_visium_sample_tree(tmp_path: Path, sampleid: str) -> Path:
    """Create a fake Visium sample directory for path tests."""
    sample_path = tmp_path / sampleid
    spatial_rna = sample_path / "spatial_rna"
    spatial = spatial_rna / "spatial"

    spatial.mkdir(parents=True)
    (spatial_rna / "filtered_feature_bc_matrix.h5").touch()
    (spatial / "tissue_positions_list.csv").touch()

    return sample_path


def create_visium_base_tree(tmp_path: Path) -> Path:
    """Create a fake directory where sample_path is already spatial_rna."""
    spatial_rna = tmp_path / "spatial_rna"
    spatial_rna.mkdir(parents=True)
    (spatial_rna / "filtered_feature_bc_matrix.h5").touch()
    return spatial_rna


def _write_10x_h5_counts(
    path: Path,
    *,
    sampleid: str = Data.SAMPLEID,
    obs_names: Sequence[str] = VisiumData.OBS_NAMES,
    var_names: Sequence[str] = VisiumData.VAR_NAMES,
    x_values: Sequence[Sequence[int]] = VisiumData.RNA_X,
) -> None:
    """Write a minimal 10x HDF5 count matrix for Visium fixtures."""
    matrix = np.asarray(x_values, dtype=np.int64).T
    data = []
    indices = []
    indptr = [0]
    for column_index in range(matrix.shape[1]):
        column = matrix[:, column_index]
        nonzero_indices = np.flatnonzero(column)
        indices.extend(nonzero_indices.tolist())
        data.extend(column[nonzero_indices].tolist())
        indptr.append(len(data))

    byte_obs_names = np.asarray(obs_names, dtype="S")
    byte_var_names = np.asarray(var_names, dtype="S")
    feature_types = np.asarray(["Gene Expression"] * len(var_names), dtype="S")
    genomes = np.asarray(["synthetic"] * len(var_names), dtype="S")

    with h5py.File(path, "w") as handle:
        handle.attrs["library_ids"] = np.asarray([sampleid], dtype="S")
        handle.attrs["chemistry_description"] = "synthetic"
        handle.attrs["software_version"] = "synthetic"
        group = handle.create_group("matrix")
        group.create_dataset("data", data=np.asarray(data, dtype=np.int64))
        group.create_dataset("indices", data=np.asarray(indices, dtype=np.int64))
        group.create_dataset("indptr", data=np.asarray(indptr, dtype=np.int64))
        group.create_dataset("shape", data=np.asarray(matrix.shape, dtype=np.int64))
        group.create_dataset("barcodes", data=byte_obs_names)
        features = group.create_group("features")
        features.create_dataset("id", data=byte_var_names)
        features.create_dataset("name", data=byte_var_names)
        features.create_dataset("feature_type", data=feature_types)
        features.create_dataset("genome", data=genomes)


def _write_png(path: Path, rgb: tuple[int, int, int]) -> None:
    """Write a small RGB PNG for synthetic Visium fixtures."""
    image = np.zeros((8, 8, 3), dtype=np.uint8)
    image[:, :] = rgb
    # OpenCV uses BGR order, so convert RGB to BGR before saving
    array_bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)

    # Save to disk
    cv2.imwrite(path, array_bgr)


def write_annotations_csv(path: Path, obs_names: Sequence[str]) -> None:
    """Write a minimal CSV for Visium cell annotations."""
    annotations = ["healthy" if i % 2 == 0 else "diseased" for i in range(len(obs_names))]
    df = pd.DataFrame({"barcode": obs_names, "pathology_annotations": annotations})
    df.to_csv(path, index=False)


def make_visium_sample(
    sample_path: Path,
    *,
    sampleid: str = Data.SAMPLEID,
    obs_names: Sequence[str] = VisiumData.OBS_NAMES,
    var_names: Sequence[str] = VisiumData.VAR_NAMES,
    in_tissue: Sequence[int] = VisiumData.IN_TISSUE,
    x_values: Sequence[Sequence[int]] = VisiumData.RNA_X,
) -> None:
    """Write minimal Space Ranger-style RNA files for Visium fixtures."""
    sample_path = sample_path / sampleid
    spatial_rna_path = sample_path / "spatial_rna"
    spatial_path = spatial_rna_path / "spatial"
    spatial_path.mkdir(parents=True, exist_ok=True)

    _write_10x_h5_counts(
        spatial_rna_path / "filtered_feature_bc_matrix.h5",
        sampleid=sampleid,
        obs_names=obs_names,
        var_names=var_names,
        x_values=x_values,
    )
    positions = pd.DataFrame(
        {
            "barcode": obs_names,
            "in_tissue": in_tissue,
            "array_row": range(len(obs_names)),
            "array_col": range(len(obs_names)),
            "pxl_row_in_fullres": [10 * (index + 1) for index in range(len(obs_names))],
            "pxl_col_in_fullres": [20 * (index + 1) for index in range(len(obs_names))],
        }
    )
    positions.to_csv(spatial_path / "tissue_positions_list.csv", header=False, index=False)
    scalefactors = {
        "spot_diameter_fullres": 10.0,
        "tissue_hires_scalef": 1.0,
        "tissue_lowres_scalef": 0.5,
    }
    (spatial_path / "scalefactors_json.json").write_text(
        json.dumps(scalefactors), encoding="utf-8"
    )
    _write_png(spatial_path / "tissue_hires_image.png", (255, 0, 0))
    _write_png(spatial_path / "tissue_lowres_image.png", (0, 0, 255))


def make_visium_project(
    path: Path, sampleids: tuple[str, ...], isgood: Sequence[bool] | None = None
) -> Path:
    """Create a minimal Visium project tree with a samples CSV."""
    for sampleid in sampleids:
        make_visium_sample(path, sampleid=sampleid)
    samples = pd.DataFrame({"sampleid": sampleids})
    if isgood is not None:
        samples["isgood"] = isgood
    #
    samples.to_csv(path / "samples.csv", index=False)
    return path
