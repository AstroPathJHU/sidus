"""Tests for loading AstroPath samples."""

import pytest

from sidus import io
from sidus.testing.test_io import create_astropath_sample


class TestLoadAstroPath:
    """`io.load_astropath` on an AstroPath sample."""

    @pytest.mark.parametrize(
        ("origin", "merge_config", "cells_table", "cells_boundaries", "cells"),
        [
            ("cells", False, False, False, []),
            ("cells", False, True, False, ["mIF", "cells_positions"]),
            ("cells", False, False, True, ["cells_boundaries"]),
            ("cells", False, True, True, ["mIF", "cells_positions", "cells_boundaries"]),
            ("cells", True, False, False, []),
            ("cells", True, True, False, ["mIF", "cells_positions"]),
            ("cells", True, False, True, ["cells_boundaries"]),
            ("cells", True, True, True, ["mIF", "cells_positions", "cells_boundaries"]),
            ("inform_data", True, True, False, ["mIF", "cells_positions"]),
        ],
        ids=[
            "off",
            "table",
            "bounds",
            "both",
            "cfg-off",
            "cfg-table",
            "cfg-bounds",
            "cfg-both",
            "inform",
        ],
    )
    def test_loads_elements_of_each_cell_flag_when_on(
        self, tmp_path, origin, merge_config, cells_table, cells_boundaries, cells
    ):
        """Each cell flag loads its elements beside the annotations, from parquet or InForm."""
        sample = create_astropath_sample(tmp_path, "1", dbload=True, **{origin: True})
        flags = {"cells_table": cells_table, "cells_boundaries": cells_boundaries}
        sdata = io.load_astropath(1, sample, merge_config=merge_config, **flags)
        shapes = {"mIF": (10, 7), "cells_positions": (10, 4), "cells_boundaries": (10, 2)}
        expected = {"annotations": (2, 11)} | {name: shapes[name] for name in cells}
        loaded = {name: sdata[name].shape for name in [*sdata.tables, *sdata.shapes]}
        loaded |= {name: points.compute().shape for name, points in sdata.points.items()}

        assert loaded == {f"sampleid_1_{name}": shape for name, shape in expected.items()}
