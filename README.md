# 🎞️ Animator

Animates a variable on a map, as **mp4** or **gif**: any projection,
coastlines, a colour bar, the time in the title. A
[Freva](https://github.com/freva-org/freva-nextgen) tool from
[freva-forge](https://github.com/freva-forge).

It draws **regular lon/lat**, **curvilinear** (rotated pole) and
**HEALPix** data as they are. **Unstructured** grids (ICON and the like)
are remapped to HEALPix with [grid-doctor](https://github.com/freva-org/grid-doctor)
first, and any grid can be (`regrid_to_healpix=true`).

## Running it

```console
freva-client tool run animator variable=tas project=cmip6 experiment=historical \
    model=mpi-esm1-2-lr time_frequency=mon start=2000-01-01 end=2004-12-31 \
    projection=Robinson output_unit=degC --follow
```

A few more:

```console
# seasonal means of the North Atlantic, as a gif
freva-client tool run animator variable=pr ... time_mean=QS-DEC \
    lonlatbox=-80,20,0,70 cmap=Blues format=gif

# an ICON run on its native grid (remapped to HEALPix level 8)
freva-client tool run animator variable=tas ... healpix_level=8 \
    projection=Orthographic central_longitude=10 central_latitude=45
```

`freva-client tool show animator` lists every parameter.

With `lonlatbox`, the map shows that region (in a conic projection a bit
more, in its corners), and the colours span what the map shows, not the
whole globe.

## Results

- the animation (`<variable>_<model>_<experiment>_<frequency>.mp4` or `.gif`),
- a PNG of the first frame (the preview in the history).

## Developing it

You need [pixi](https://pixi.sh):

```console
pixi run sample-data
pixi run -e test check
pixi run -e test test
pixi run -e test freva-tool try . variable=tas format=gif \
    --files input_files='sample-data/healpix/tas_mon_2000_nside32.nc'
```

The code is in `src/animator/`: `options.py` (the parameters),
`grids.py` (which grid, HEALPix as an image via healpix-geo),
`prepare.py` (files to frames, remapping with grid-doctor), `render.py`
(the map and the animation).
