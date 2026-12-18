"""Posterior median maps on the grid of the Vecchia joint draws (vecchia_540/tif).

The median rasters ("540 rasters/Resistance_median_<year>.flt") are per-pixel posterior medians of
p = expit(eta) on the fine PfPR grid. A Vecchia draw is on the grid of k x k blocks of that grid
(anchored at the north-west corner, incomplete blocks on the south/east edges, a block valid if any of
its fine pixels is), with block value expit(f(block centre) + beta_1 (t - 1990) + beta_2 * mean PfPR),
i.e. approximately expit of the block mean of the linear predictor eta. The comparable median map is
therefore averaged in logit space:

    p_block = expit(mean over the block's valid fine pixels of logit(median p)),

using that the median commutes with the monotone logit. Output: Float32 GeoTIFFs with the draws'
extent, pixel size and NODATA (-9999), in median_540/tif/Resistance_median_<year>.tif.

    python aggregate_median.py                 # k = 5, years 1990-2020
    python aggregate_median.py -k 5 --linear   # plain block mean of p instead (for comparison)
"""
import argparse
import os

import numpy as np
from osgeo import gdal
from scipy.special import expit, logit

gdal.UseExceptions()

HERE = os.path.dirname(os.path.abspath(__file__))
NODATA = -9999.0


def block_mean(a, valid, k):
    """Mean of valid entries over k x k blocks anchored at the top-left; (mean, any valid)."""
    ny, nx = a.shape
    py, px = -ny % k, -nx % k
    a = np.pad(np.where(valid, a, 0.0), ((0, py), (0, px)))
    valid = np.pad(valid, ((0, py), (0, px)))
    by, bx = a.shape[0] // k, a.shape[1] // k
    s = a.reshape(by, k, bx, k).sum(axis=(1, 3), dtype=np.float64)
    n = valid.reshape(by, k, bx, k).sum(axis=(1, 3))
    with np.errstate(invalid='ignore', divide='ignore'):
        return s / n, n > 0


def aggregate(src_path, dst_path, k, linear=False):
    src = gdal.Open(src_path)
    gt = list(src.GetGeoTransform())
    band = src.GetRasterBand(1)
    a = band.ReadAsArray().astype(np.float64)
    valid = np.isfinite(a) & (a != band.GetNoDataValue())
    assert np.all((a[valid] > 0) & (a[valid] < 1)), 'median outside (0, 1): logit undefined'
    if linear:
        m, ok = block_mean(a, valid, k)
    else:
        m, ok = block_mean(logit(np.where(valid, a, 0.5)), valid, k)
        m = expit(m)
    gt[1] *= k; gt[2] *= k; gt[4] *= k; gt[5] *= k
    dst = gdal.GetDriverByName('GTiff').Create(dst_path, m.shape[1], m.shape[0], 1, gdal.GDT_Float32)
    dst.SetGeoTransform(gt)
    dst.SetProjection(src.GetProjection())
    out = dst.GetRasterBand(1)
    out.SetNoDataValue(NODATA)
    out.WriteArray(np.where(ok, m, NODATA).astype(np.float32))
    dst.FlushCache()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--in-dir', default=os.path.join(HERE, '540 rasters'))
    p.add_argument('--out-dir', default=None, help='default median_540/tif (median_540/tif_linear with --linear)')
    p.add_argument('-k', type=int, default=5, help='block size per dimension (default 5, as the draws)')
    p.add_argument('--years', type=int, nargs=2, default=(1990, 2020))
    p.add_argument('--linear', action='store_true', help='average p itself rather than logit(p)')
    args = p.parse_args()
    out_dir = args.out_dir or os.path.join(HERE, 'median_540', 'tif_linear' if args.linear else 'tif')
    os.makedirs(out_dir, exist_ok=True)
    for yr in range(args.years[0], args.years[1] + 1):
        dst = os.path.join(out_dir, 'Resistance_median_%d.tif' % yr)
        aggregate(os.path.join(args.in_dir, 'Resistance_median_%d.flt' % yr), dst, args.k, args.linear)
        print(dst, flush=True)


if __name__ == '__main__':
    main()
