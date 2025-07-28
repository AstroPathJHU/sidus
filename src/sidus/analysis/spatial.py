"""
This module provides functions for calculating spatial statistics.

The neighborhood networks and lagged vectors are computed in the
tools module, while the spatial statistics are computed here.
Spatial statistics are used to analyze the spatial distribution of
points, shapes, or other spatial data. They can be used to
detect patterns, clusters, or other spatial relationships in the data.
Spatial statistics can be broadly categorized into point pattern analysis
and geostatistics.

Point pattern analysis focuses on the spatial arrangement of points,
while geostatistics focuses on the spatial arrangement of continuous
variables.

Examples for point pattern analysis include Ripley's K-function,
G-functions, nearest neighbor distance, the 2-point correlation function,
and mark-mark correlation functions.

Examples for geostatistics include Moran's I, Geary's C,
and semivariograms.

Methods for spatial regression, such as geographically weighted regression,
are also considered spatial statistics, as they account for the spatial
arrangement of the data as a regression model.
"""
