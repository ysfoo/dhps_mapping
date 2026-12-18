"""GeoTIFF output for dhps_mapping rasters, replacing the R flt -> tif step.

Two ways to use it (neither requires editing the existing scripts):

1. Write .tif files directly while the model scripts run. Call
   `enable_tif_export()` before the plotting functions, e.g. in a new run script:

       import export_tif
       export_tif.enable_tif_export()          # keep_flt=False to drop .flt/.hdr
       from dhps_run_functions import *
       RePlotCommands_from_raster()

   Every `map_utils.export_raster(..., 'flt', ...)` call then also writes
   `<name>.tif` next to `<name>.flt`.

2. Convert .flt/.hdr files that already exist:

       python export_tif.py "540 rasters"                 # every .flt in the folder
       python export_tif.py "540 rasters" -p Resistance_median_ -o ../../rasters
"""
import argparse
import glob
import os

import map_utils
from osgeo import gdal

gdal.UseExceptions()

_original_export_raster = map_utils.export_raster


def flt_to_tif(flt_path, tif_path=None):
    """Convert an ESRI .flt/.hdr pair to a GeoTIFF (same values, NODATA, extent)."""
    if tif_path is None:
        tif_path = os.path.splitext(flt_path)[0] + '.tif'
    gdal.Translate(tif_path, flt_path, format='GTiff')
    return tif_path


def enable_tif_export(keep_flt=True):
    """Patch map_utils.export_raster so 'flt' exports also produce a .tif."""
    def export_raster(lon, lat, data, name, path, type, view='y-x+'):
        _original_export_raster(lon, lat, data, name, path, type, view)
        if type == 'flt':
            base = os.path.join(path, name)
            flt_to_tif(base + '.flt', base + '.tif')
            if not keep_flt:
                os.remove(base + '.flt')
                os.remove(base + '.hdr')
    map_utils.export_raster = export_raster


def disable_tif_export():
    map_utils.export_raster = _original_export_raster


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Convert .flt/.hdr rasters to .tif')
    parser.add_argument('folder', help='folder containing .flt/.hdr files')
    parser.add_argument('-p', '--prefix', default='', help='only convert files starting with this')
    parser.add_argument('-o', '--out', default=None, help='output folder (default: same folder)')
    args = parser.parse_args()

    out = args.out or args.folder
    os.makedirs(out, exist_ok=True)
    for flt in sorted(glob.glob(os.path.join(args.folder, args.prefix + '*.flt'))):
        tif = os.path.join(out, os.path.splitext(os.path.basename(flt))[0] + '.tif')
        flt_to_tif(flt, tif)
        print(tif)
