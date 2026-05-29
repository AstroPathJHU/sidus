"""Constants used throughout the package for data methods."""

from dataclasses import dataclass
from typing import ClassVar


@dataclass
class RNADCONST:
    """constants used throughout the package for rna data methods."""

    GENE_SET_COUNTS: ClassVar[str] = "gene_set_counts"


@dataclass
class GENESETCONST:
    """Gene sets to use.

    Genes are from scanpy book tutorial.
    """

    #
    NAIVE_CD20_B_CELLS: ClassVar[list[str]] = [
        "MS4A1",
        "IL4R",
        "IGHD",
        "FCRL1",
        "IGHM",
    ]
    NAIVE_CD20_B_CELLS_ID: ClassVar[str] = "Naive CD20+ B"
    #
    B_CELLS: ClassVar[list[str]] = [
        "MS4A1",
        "ITGB1",
        "COL4A4",
        "PRDM1",
        "IRF4",
        "PAX5",
        "BCL11A",
        "BLK",
        "IGHD",
        "IGHM",
    ]  # Note IGHD and IGHM are negative markers
    B_CELLS_ID: ClassVar[str] = "B cells"
    #
    PLASMA_CELLS: ClassVar[list[str]] = [
        "MZB1",
        "HSP90B1",
        "FNDC3B",
        "PRDM1",
        "IGKC",
        "JCHAIN",
    ]
    PLASMA_CELLS_ID: ClassVar[str] = "Plasma Cells"
    #
    PLASMABLAST_CELLS: ClassVar[list[str]] = [
        "XBP1",
        "PRDM1",
        "PAX5",
    ]  # Note PAX5 is a negative marker
    PLASMABLAST_CELLS_ID: ClassVar[str] = "Plasmablast Cells"
    #
    CD4_T_CELLS: ClassVar[list[str]] = ["CD4", "IL7R", "TRBC2"]
    CD4_T_CELLS_ID: ClassVar[str] = "CD4 T Cells"
    #
    CD8_T_CELLS: ClassVar[list[str]] = [
        "CD8A",
        "CD8B",
        "GZMK",
        "GZMA",
        "CCL5",
        "GZMB",
        "GZMH",
        "GZMA",
    ]
    CD8_T_CELLS_ID: ClassVar[str] = "CD8 T Cells"
    #
    T_NAIVE_CELLS: ClassVar[list[str]] = ["LEF1", "CCR7", "TCF7"]
    T_NAIVE_CELLS_ID: ClassVar[str] = "Naive T Cells"
    #
    PDC_CELLS: ClassVar[list[str]] = ["GZMB", "IL3RA", "COBLL1", "TCF4"]
    PDC_CELLS_ID: ClassVar[str] = "pDC Cells"
    #
    CD3_T_CELLS: ClassVar[list[str]] = ["CD3E"]
    CD3_T_CELLS_ID: ClassVar[str] = "CD3E"
    #
    PAN_T_CELLS: ClassVar[list[str]] = (
        CD4_T_CELLS + CD8_T_CELLS + T_NAIVE_CELLS + CD3_T_CELLS
    )
    PAN_T_CELLS_ID: ClassVar[str] = "Pan T Cells"
    #
    PAN_B_CELLS: ClassVar[list[str]] = (
        NAIVE_CD20_B_CELLS + B_CELLS + PLASMA_CELLS + PLASMABLAST_CELLS
    )
    PAN_B_CELLS_ID: ClassVar[str] = "Pan B Cells"
    #
    T_CELL_SETS: ClassVar[dict[str, list[str]]] = {
        PAN_T_CELLS_ID: PAN_T_CELLS,
        CD3_T_CELLS_ID: CD3_T_CELLS,
        T_NAIVE_CELLS_ID: T_NAIVE_CELLS,
        CD8_T_CELLS_ID: CD8_T_CELLS,
        CD4_T_CELLS_ID: CD4_T_CELLS,
    }
    #
    B_CELL_SETS: ClassVar[dict[str, list[str]]] = {
        PAN_B_CELLS_ID: PAN_B_CELLS,
        NAIVE_CD20_B_CELLS_ID: NAIVE_CD20_B_CELLS,
        B_CELLS_ID: B_CELLS,
        PLASMA_CELLS_ID: PLASMA_CELLS,
        PLASMABLAST_CELLS_ID: PLASMABLAST_CELLS,
    }
    #
    DEFAULT_LYMPHOCYTE_GENE_SETS: ClassVar[dict[str, dict[str, list[str]]]] = {
        "t_cells": T_CELL_SETS,
        "b_cells": B_CELL_SETS,
    }
