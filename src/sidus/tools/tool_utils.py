"""utilies or common elements used primarily by tools module"""

import dask.array as da
from numpy import array
from numpy.random import RandomState as NumpyRand


class RandomState(NumpyRand):
    """
    A subclass to avoid a igraph / scanpy bug
    """

    def getrandbits(self, k: int) -> int:
        """create a new bound and run super"""
        return super().tomaxint() & ((1 << k) - 1)

    def randint(self, lo: int, hi: int) -> int:
        """create a new bound and run super"""
        return super().randint(lo, hi + 1)


class ColorTransform:
    """
    Used to apply the color transformations, mainly used by plotting methods.
    """

    MIXING_MATRIX = array(
        [
            [0.53125, 0.53125, 0.53125],
            [0.06640625, 0.99609375, 0.0],
            [0.81640625, 0.0, 0.0],
            [0.99609375, 0.94921875, 0.0],
            [0.5703125, 0.23828125, 0.0],
            [0.0, 0.46484375, 0.99609375],
            [0.99609375, 0.0, 0.99609375],
            [0.8, 0.8, 0.8],
            [0.0, 0.0, 0.0],
        ]
    )

    def __init__(
        self, image=None, cmap=None, ctransform="linear", ctransform_kwargs=None
    ):
        self.image = image
        if cmap is None:
            cmap = self.MIXING_MATRIX
        self.cmap = cmap
        self.ctransform = ctransform
        self.ctransform_kwargs = self._parse_args(ctransform, ctransform_kwargs)
        self.img_shape = None

    def _parse_args(self, ctransform, ctransform_kwargs):
        #
        if ctransform_kwargs is None:
            ctransform_kwargs = {}
        #
        if ctransform == "asinh":
            ctransform_kwargs = dict(ctransform_kwargs)
            ctransform_kwargs.setdefault("scaling", 150)
            ctransform_kwargs.setdefault("contrast", 1)
            ctransform_kwargs.setdefault("epslion", 1e-6)
        #
        return ctransform_kwargs

    def _apply_multi_channel_scaling(self):
        #
        colvector = self.image.stack(spatial=["y", "x"]).transpose(
            "spatial", "c"
        )
        max_vals = colvector.max(dim="spatial")
        #
        if self.ctransform == "asinh":
            #
            return (
                float(self.ctransform_kwargs["scaling"])
                * da.arcsinh(
                    float(self.ctransform_kwargs["contrast"])
                    * colvector
                    / (max_vals + self.ctransform_kwargs["epslion"])
                ).compute()
            )
        if self.ctransform == "linear":
            return colvector.compute()
        raise ValueError(self.ctransform)

    def _do_color_transformation(self, rgb_vec):
        rgb_vec = da.dot(
            rgb_vec.data,
            self.cmap[: self.img_shape[0]],
        )
        rgb_vec = da.clip(rgb_vec, 0, 255).astype("uint8")
        #
        return rgb_vec.reshape(self.img_shape[1], self.img_shape[2], 3)

    def get_display_image(self):
        """emoty"""
        self.img_shape = self.image.shape
        # grey scale
        if len(self.img_shape) == 2:
            return self.image
        # rgb image
        if self.img_shape[0] == 3:
            return self.image.transpose("y", "x", "c")
        # multi-channel
        if self.img_shape[0] < self.cmap.shape[1]:
            raise ValueError("cmap not valid")
        #
        rgb_vec = self._apply_multi_channel_scaling()
        return self._do_color_transformation(rgb_vec)
