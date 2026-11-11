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
