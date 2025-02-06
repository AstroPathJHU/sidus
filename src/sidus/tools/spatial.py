"""
For spatial tools and stuff.
"""

import numpy as np
from shapely import unary_union

from .sdata_utils.accessors import ShapesHandler
from ..io._ioutils import add_astro_shape


def join_geoms_on_category(
    sdata,
    sampleid=None,
    element_id=None,
    column=None,
    table_name=None,
    label=None,
):
    """
    Joins multiple geometeries from a spatialdata object into one.

    Args:
        sdata: the spatial data
        sampleid: a sampleid for the plots (will try to look up element and
            table_name)
        element_id: The shape to start with
        column: A column to group the join on from the table
        table_name: The table with the column
        label: A new label for the shape.
    """
    shape_w_col = ShapesHandler(
        sdata,
        sampleid=sampleid,
        element_id=element_id,
        column=column,
        table_name=table_name,
    ).shapes
    radius = shape_w_col.radius.iloc[0]
    # merge regions with the same spot next to it, then clean up each group.
    shape_w_col["geometry"] = shape_w_col["geometry"].buffer(radius * 1.5)
    #
    merged_gdf = (
        shape_w_col.groupby(column, observed=True)
        .agg({"geometry": unary_union})
        .reset_index()
    )
    #
    # grow and shrink each group again by 4 spots to fill holes
    #
    merged_gdf["geometry"] = (
        merged_gdf.set_geometry("geometry").buffer(radius).buffer(-radius)
    )
    # filter regions less than two spots in size
    merged_gdf = merged_gdf.set_geometry("geometry").explode(ignore_index=True)
    merged_gdf["area"] = merged_gdf.geometry.area
    merged_gdf = merged_gdf[
        merged_gdf["area"] >= 2 * np.pi * (50 * 2) ** 2
    ].reset_index(drop=True)
    #
    # grow and shrink each group again by 4 spots to fill holes
    #
    # merged_gdf["geometry"] = merged_gdf.buffer(radius * 2).buffer(-radius * 2)
    #
    # now remove regions if they are completely inside others
    #
    merged_gdf = merged_gdf.sort_values(by="area", ascending=False)
    #
    # final_geometries = []
    # assigned_spots = set()
    #
    # for _, row in merged_gdf.iterrows():
    #    geom = row.geometry
    #    remaining_spots = shape_w_col.loc[
    #        ~shape_w_col.index.isin(assigned_spots), "geometry"
    #    ]
    #    contained_spots = remaining_spots[
    #        remaining_spots.within(geom)
    #    ].index.tolist()
    #    if contained_spots:
    #        assigned_spots.update(contained_spots)
    #        final_geometries.append(geom)
    #    else:
    #        final_geometries.append(None)
    #
    # merged_gdf["geometry"] = final_geometries
    # merged_gdf = merged_gdf.dropna(subset=["geometry"]).reset_index(drop=True)
    merged_gdf = merged_gdf.rename({column: "lname"}, axis=1).set_index("lname")
    # clean up again... shouldn't be needed
    merged_gdf["geometry"] = (
        merged_gdf.set_geometry("geometry")
        .buffer(radius * 2.5)
        .buffer(-radius * 2.5)
    )
    #
    if label is None:
        label = f"{sampleid}_regions"
    add_astro_shape(sdata, merged_gdf.set_geometry("geometry"), label=label)
