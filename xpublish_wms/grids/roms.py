from typing import Optional, TypeVar, Union

import dask.array as dask_array
import numpy as np
import xarray as xr

from xpublish_wms.grids.grid import Grid, RenderMethod
from xpublish_wms.utils import to_lnglat_allow_over, to_mercator

_GridData = TypeVar("_GridData", bound=Union[xr.DataArray, xr.Dataset])


class ROMSGrid(Grid):
    def __init__(self, ds: xr.Dataset):
        self.ds = ds

    @staticmethod
    def recognize(ds: xr.Dataset) -> bool:
        return "grid_topology" in ds.cf.cf_roles

    @property
    def name(self) -> str:
        return "roms"

    @property
    def render_method(self) -> RenderMethod:
        return RenderMethod.Triangle

    @property
    def crs(self) -> str:
        return "EPSG:4326"

    def grid_mask(self, grid_point: str) -> Optional[xr.DataArray]:
        """The land/sea mask for one of the staggered grids, eg 'rho' or 'u'."""

        # use the wet/dry mask when available, otherwise use the standard mask.
        mask = self.ds.get(f"wetdry_mask_{grid_point}")
        if mask is None:
            mask = self.ds.get(f"mask_{grid_point}")
        if mask is None:
            return None

        if "time" in mask.cf.coords:
            mask = mask.cf.isel(time=0, drop=True)

        return mask.squeeze(drop=True)

    def mask(
        self,
        da: _GridData,
        indexers: Optional[dict[str, slice]] = None,
    ) -> _GridData:
        mask = self.grid_mask(da.cf["latitude"].name.split("_")[-1])
        if indexers is not None:
            da = da.isel(indexers)
            if mask is not None:
                mask = mask.isel(indexers, missing_dims="ignore")
        if mask is None:
            return da

        # deal with float error found in older roms datasets
        return da.where(mask > 0.99)

    def project(
        self,
        da: xr.DataArray,
        crs: str,
        render_context: Optional[dict] = None,
    ) -> tuple[xr.DataArray, dict]:
        if render_context is None:
            render_context = {}
        if not render_context.get("masked", False):
            da = self.mask(da)

        if crs == "EPSG:4326":
            da = da.assign_coords({"x": da.cf["longitude"], "y": da.cf["latitude"]})
        elif crs == "EPSG:3857":
            x, y = to_mercator.transform(da.cf["longitude"], da.cf["latitude"])
            x_chunks = (
                da.cf["longitude"].chunks if da.cf["longitude"].chunks else x.shape
            )
            y_chunks = da.cf["latitude"].chunks if da.cf["latitude"].chunks else y.shape

            da = da.assign_coords(
                {
                    "x": (
                        da.cf["longitude"].dims,
                        dask_array.from_array(x, chunks=x_chunks),
                    ),
                    "y": (
                        da.cf["latitude"].dims,
                        dask_array.from_array(y, chunks=y_chunks),
                    ),
                },
            )

            da = da.unify_chunks()

        return da, render_context

    def _valid_cells(self, corner_ll, corner_lr, corner_ur, corner_ul):
        # most models - cell is valid if lower left corner is finite
        valid = np.isfinite(corner_ll)

        # Some models can have unusable coordinates at masked corners.
        if any(
            sub in self.ds.attrs.get("title", "").lower()
            for sub in ("cbofs", "dbofs", "nyofs")
        ):
            valid = (
                valid
                & np.isfinite(corner_lr)
                & np.isfinite(corner_ur)
                & np.isfinite(corner_ul)
            )
        return valid

    @staticmethod
    def _cell_triangles(eta, xi, n_xi):
        # split cell into triangles for trimesh rendering
        lower_left = eta * n_xi + xi
        offsets = np.array([[0, 1, n_xi + 1], [0, n_xi + 1, n_xi]])
        return (lower_left[:, None, None] + offsets).reshape(-1, 3)

    def tessellate(
        self,
        da: xr.DataArray,
        render_context: Optional[dict] = None,
    ) -> tuple[np.ndarray, dict]:
        """
        Builds the ROMS cells in a way that exactly matches the native grids for tested ROMS models (CBOFS, DBOFS, TBOFS, etc.)

        There are two main ways to interpret the rho points of a ROMS grid as quads.
        The old way in this plugin (using quadmesh) treated rho points as the cell centers,
        and expanded the grid by one cell in each direction to get the corners of each cell.
        However, the output grid does not match the real ROMS native grid when using this approach.

        We now interpret rho points is as the corners of the cells, which exactly matches
        the native ROMS grid. The complication is that the ROMS grid has masked cells,
        and the approach for dealing with these masked cells varies from model to model.

        On most models, the masked cells have valid lat/lng even in the mask, but the values
        of masked cells are set to -9999. To render these models, we simply look at the
        lower left corner `pts[i,j]` of each potential cell, and if that corner has valid data,
        we render a cell `pts[i,j] / [i,j+1] / [i+1,j+1] / [i+1,j]` as two triangles and fill
        the cell with the value of the lower-left corner `data[i,j]`.

        However, certain ROMS models (CBOFS, DBOFS, NYOFS are known examples)
        have masked cells that do not have valid lat/lng, and instead have wildly varying
        lat/lng values. If we render these models using the same approach as above,
        we will end up with many broken / smeared cells. For these models specifically,
        we need to check if ALL FOUR corners of a potential cell have valid data, instead of
        just the lower-left corner.

        Even if there technically are better ways of rendering this grid, the above approach is
        the only way to exactly match the native ROMS grid for all tested models. Another benefit
        is that directly rendering the quads as triangles is considerably faster than using quadmesh,
        which has to infer the corners of each cell.
        """
        if render_context is None:
            render_context = {}
        x = np.asarray(da.x.values)
        y = np.asarray(da.y.values)
        z = np.asarray(da.values)

        corner_ll = z[:-1, :-1]
        valid = self._valid_cells(corner_ll, z[:-1, 1:], z[1:, 1:], z[1:, :-1])
        eta, xi = np.nonzero(valid)
        triangles = self._cell_triangles(eta, xi, z.shape[1])

        # Both triangles of a quad take the lower-left corner's value
        cell_z = corner_ll[eta, xi]
        tri_z = np.repeat(cell_z, 2)

        render_context["tri_x"] = x.reshape(-1)
        render_context["tri_y"] = y.reshape(-1)
        render_context["tri_z"] = tri_z

        return triangles, render_context

    def filter_by_bbox(self, da, bbox, crs, render_context: Optional[dict] = {}):
        da = self.mask(da)
        render_context["masked"] = True

        if crs == "EPSG:3857":
            bbox = to_lnglat_allow_over.transform(
                [bbox[0], bbox[2]],
                [bbox[1], bbox[3]],
            )
            bbox = [bbox[0][0], bbox[1][0], bbox[0][1], bbox[1][1]]

        # Get the x and y values
        x = da.cf["longitude"]
        y = da.cf["latitude"]

        if x.dims != y.dims or x.ndim != 2:
            raise Exception("Mismatched dims for filter_by_bbox")

        # masked/land cells can carry filler positions (eg. in cbofs, dbofs), so they cannot be trusted to say
        # where the grid is or whether they are in view
        mask = self.grid_mask(x.name.split("_")[-1])
        known = None
        if mask is not None and mask.shape == x.shape:
            # deal with float error found in older roms datasets
            known = np.asarray(mask.values) > 0.99

        lng = np.asarray(x.values)
        lat = np.asarray(y.values)

        adjust_lng = 0
        in_grid = lng if known is None else lng[known]
        if in_grid.size:
            if np.min(in_grid) < -180:
                adjust_lng = 360
            elif np.max(in_grid) > 180:
                adjust_lng = -360

        lng = lng + adjust_lng

        # check which cells are in view using a joint lng/lat test to prevent mixing up rows and columns
        hits = (
            (lng >= bbox[0] - 0.0)
            & (lng <= bbox[2] + 0.0)
            & (lat >= bbox[1] - 0.0)
            & (lat <= bbox[3] + 0.0)
        )

        inside = hits if known is None else hits & known

        # skipping masking / bbox filtering altogether can cause data that should always be masked to be included
        # the filtered dataset is always used even when all data is filtered (for now)

        # if not inside.any():
        # raise Exception("No fully visible cells in bbox (skipping)")

        # Take a contiguous window around the visible cells rather than the
        # individual indices: dropping interior rows/columns would stitch cells
        # together that are nowhere near each other on the grid
        sel_dims = {}
        for axis, dim in enumerate(x.dims):
            hits = np.where(inside.any(axis=1 - axis))[0]
            if hits.size == 0:
                sel_dims = {dim: slice(0, 0) for dim in x.dims}
                break

            low = max(int(hits[0]) - 2, 0)
            high = min(int(hits[-1]) + 3, inside.shape[axis])

            # Keep at least one full cell in each direction, otherwise the data
            # squeezes down to a line and can no longer be rendered as quads
            if high - low < 2:
                low = max(high - 2, 0)
                high = min(low + 2, inside.shape[axis])

            sel_dims[dim] = slice(low, high)

        da = da.isel(sel_dims)
        return da, render_context

    def _cells_at_point(
        self,
        x: np.ndarray,
        y: np.ndarray,
        point_x: float,
        point_y: float,
    ) -> list[tuple[int, int]]:
        # Return the indices of the cells that contain the given point.

        if min(x.shape) < 2:
            return []

        # The point is considered to be inside a cell if it lies within the
        # quadrilateral defined by the cell's four corner points. This is done
        # by first identifying candidate cells whose bounding boxes contain the
        # point, and then refining the selection using a triangle-based test
        # to account for the actual shape of the cell.
        def brackets(values, point):
            corners = np.lib.stride_tricks.sliding_window_view(values, (2, 2))
            return (np.fmin.reduce(corners, axis=(-2, -1)) <= point) & (
                point <= np.fmax.reduce(corners, axis=(-2, -1))
            )

        # find candidate cells whose bounding boxes contain the point
        n_xi = x.shape[1]
        eta, xi = np.nonzero(brackets(x, point_x) & brackets(y, point_y))

        # For each candidate cell, generate the triangles that make up the cell.
        # This allows for a more accurate point-in-cell test that accounts for the
        # actual shape of the quadrilateral, rather than just its bounding box.
        triangles = self._cell_triangles(eta, xi, n_xi)
        tx, ty = x.ravel()[triangles], y.ravel()[triangles]
        finite = (np.isfinite(tx) & np.isfinite(ty)).all(axis=1)
        triangles, tx, ty = triangles[finite], tx[finite], ty[finite]

        # Use the same half-open edge convention as the triangle rasterizer.
        area = (tx[:, 1] - tx[:, 0]) * (ty[:, 2] - ty[:, 0]) - (ty[:, 1] - ty[:, 0]) * (
            tx[:, 2] - tx[:, 0]
        )
        reverse = area > 0
        tx[reverse], ty[reverse] = tx[reverse, ::-1], ty[reverse, ::-1]
        dx, dy = np.roll(tx, -1, axis=1) - tx, np.roll(ty, -1, axis=1) - ty

        # Compute the edge vectors and determine if the point lies inside each triangle.
        # The point is considered inside if it is on the correct side of all three edges.
        edge = dy * (point_x - tx) - dx * (point_y - ty)
        closed = (dy < 0) | ((dy == 0) & (dx < 0))
        inside = (area != 0) & ((edge > 0) | ((edge == 0) & closed)).all(axis=1)
        indices = np.unique(triangles[inside, 0])
        return [divmod(int(index), n_xi) for index in indices]

    def sel_lat_lng(
        self,
        subset: xr.Dataset,
        lng,
        lat,
        parameters,
    ) -> tuple[xr.Dataset, list, list]:
        """Return the flat-shaded ROMS cell value in the viewer's tile projection."""
        point_x, point_y = to_mercator.transform(lng, lat)
        if not (np.isfinite(point_x) and np.isfinite(point_y)):
            raise ValueError(f"Cannot reproject ROMS point ({lng}, {lat}) to EPSG:3857")

        point_values = {}
        spatial_dims = {}
        point_coords = {}
        for parameter in parameters:
            da = subset[parameter]
            longitude, latitude = da.cf["longitude"], da.cf["latitude"]
            if longitude.dims != latitude.dims or longitude.ndim != 2:
                raise ValueError(
                    f"Expected matching 2D ROMS coordinates for {parameter}",
                )
            eta_dim, xi_dim = longitude.dims
            spatial_dims.update({eta_dim: 0, xi_dim: 0})
            point_coords[longitude.name] = ((), lng, longitude.attrs)
            point_coords[latitude.name] = ((), lat, latitude.attrs)

            # Only read data/land masks for cells that contain the projected point (speedup)
            projected, _ = self.project(da, "EPSG:3857", {"masked": True})
            cells = self._cells_at_point(
                projected.x.values,
                projected.y.values,
                point_x,
                point_y,
            )
            value = None
            for eta, xi in cells:
                cell = self.mask(
                    da,
                    {eta_dim: slice(eta, eta + 2), xi_dim: slice(xi, xi + 2)},
                )
                corner_ll = cell.isel({eta_dim: 0, xi_dim: 0}, drop=True)
                corner_lr = cell.isel({eta_dim: 0, xi_dim: 1}, drop=True)
                corner_ur = cell.isel({eta_dim: 1, xi_dim: 1}, drop=True)
                corner_ul = cell.isel({eta_dim: 1, xi_dim: 0}, drop=True)
                cell_value = corner_ll.where(
                    self._valid_cells(corner_ll, corner_lr, corner_ur, corner_ul),
                )
                value = cell_value if value is None else value.fillna(cell_value)
            if value is None:
                value = xr.full_like(
                    da.isel({eta_dim: 0, xi_dim: 0}, drop=True),
                    np.nan,
                    dtype=np.result_type(da.dtype, np.float32),
                )
            point_values[parameter] = (value.dims, value.data, da.attrs)

        selected = subset.isel(spatial_dims).assign(point_values)
        return selected.assign_coords(point_coords), [float(lng)], [float(lat)]
