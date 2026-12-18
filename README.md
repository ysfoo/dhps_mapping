# dhps_mapping

## Environment

The code uses PyMC 2, which requires Python 3.9 and older numpy (pinned in `env/environment.yml`). It also needs two Malaria Atlas Project modules that are not on conda: `st_cov_fun` and `map_utils`. Python 3 ports of both are included in `env/`. Building `st_cov_fun` requires `gfortran`.

```bash
conda env create -f env/environment.yml
conda activate dhps_mapping
bash env/st_cov_fun/install.sh
bash env/map_utils/install.sh
```

With mamba, use `mamba env create -f env/environment.yml` for a faster solve. `conda activate` still works, as does `mamba activate` if mamba's shell integration is set up.

The ports are based on [st-cov-fun](https://github.com/malaria-atlas-project/st-cov-fun) and [map_utils](https://github.com/malaria-atlas-project/map_utils) (Anand Patil, Peter Gething; CC BY-NC-SA). `map_utils` is ported only in part: the raster I/O, `grid_convert` and `interp_geodata`.

Data paths in the scripts are hardcoded and must be edited before running.

## Vecchia joint draws and aggregated medians (dhps 540E)

Two products built on the fitted dhps 540E model, both on the grid of 5 × 5 blocks of the PfPR raster (about 25 km × 25 km; 349 × 337 pixels, 37,714 valid), 1990–2020:

- **Joint posterior-predictive draws** `vecchia_540/tif/s<k>/Resistance_jointdraw_s<k>_<year>.tif`, k = 1, …, 100. Draw k conditions on MCMC trace row 20 (k − 1) of `dhps_540/res_db.hdf5` (rows 0, 20, …, 1980) and samples the latent Gaussian process jointly over all pixels and years with a Vecchia approximation (`vecchia_draw.py`, covariance in `vecchia_cov.py`).
- **Aggregated posterior medians** `median_540/tif/Resistance_median_<year>.tif`: the fine-grid medians in `540 rasters/` averaged over the same blocks in logit space (`aggregate_median.py`).

Inputs: the committed trace and data (`dhps_540/res_db.hdf5`, `dhps_540/Replot_dict.pck`), the committed medians (`540 rasters/Resistance_median_<year>.flt`), and the Africa PfPR covariate rasters `2019_Global_PfPR/Africa_pfpr_<year>.flt/.hdr` for 2000–2017 (later years use 2017, earlier ones 2000), which are not in the repository. The draw panels need the Natural Earth 50m coastline shapefile in cartopy's data folder (they are skipped without it).

```bash
conda activate dhps_mapping
python aggregate_median.py        # median_540/tif/ (seconds)
bash vecchia_540.sh               # vecchia_540/ (~1 h on 4 cores); Slurm usage in the script header
```

`vecchia_540.sh` first selects the Vecchia ordering and conditioning sets with draw 1 and saves them to `vecchia_540/neighbours_s1/` (~3 min, 2.2 GB), then makes each draw reusing them (~30 s, 0.7 GB). The draws are deterministic: the noise seed depends only on the trace row. Besides the GeoTIFFs it writes `vecchia_540/npz/joint_draw_s<k>.npz` (`f`, `eta`, `p` and parameters), logs in `vecchia_540/logs/`, and panels in `imgs/vecchia_540/`. None of these outputs are in git; the GeoTIFFs are published as release assets (see `Artifacts.toml` in [RegionAwareMatching](https://github.com/mtsch/RegionAwareMatching/tree/main)).
