"""One joint posterior-predictive draw of the dhps surface over Africa x years,
conditional on one saved MCMC sample, via a Vecchia approximation. Draws are
numbered k = 1, 2, ... over every TRACE_THIN-th saved sample: draw k uses trace
row TRACE_THIN * (k - 1) (draw_row) and is labelled s<k> in output names.

Ordering: data first, then all raster space-time points in an approximate
maximin order (coarse-to-fine jointly in space and time) under the scaled
metric rho^2 = |u - u'|^2 + lam^2 (t - t')^2. Each raster point conditions on
m previously-ordered points (data or raster) chosen greedily by conditional
variance among nearby candidates. Method and notation: archive/docs/plan.md.
The draws in vecchia_540/ are made by vecchia_540.sh; one draw by hand:

    python vecchia_draw.py --out-dir vecchia_540 --m 60 --agg 5 --draw 1 --save-nbr vecchia_540/neighbours_s1

Outputs: <out-dir>/tif/s<k>/Resistance_jointdraw_s<k>_<year>.tif, <out-dir>/npz/joint_draw_s<k>.npz
and panels imgs/<out-dir name>/joint_draw_s<k>_panel*.png.
"""
import os

_NCPU = len(os.sched_getaffinity(0))
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMBA_NUM_THREADS'):
    os.environ.setdefault(_v, str(_NCPU))

import argparse
import pickle
import resource
import time
from contextlib import contextmanager

import numpy as np
import numba
import tables
from scipy.spatial import cKDTree
from scipy.special import expit

import vecchia_cov as vc

L_MAX = 9           # coarsest level of the ordering (2^9 = 512 cells)
# map panels: Natural Earth 50m coastlines (https://naciscdn.org/naturalearth/50m/physical/ne_50m_coastline.zip)
COAST_SHP = os.path.expanduser('~/.local/share/cartopy/shapefiles/natural_earth/physical/ne50/ne_50m_coastline.shp')
CMAP_LO = 0.2      # Blues truncated to [CMAP_LO, 1]
JITTER_REL = 1e-10  # jitter = JITTER_REL * sigma^2
BASE_YEAR = 1990    # tau = year - BASE_YEAR
CHUNK = 250_000     # raster points per neighbour/coefficient/pass chunk
SELECT = 'greedy'   # conditioning-set rule: 'greedy' or 'nearest'
CAND_C = 150        # greedy: candidate pool size (nearest predecessors under rho_c)
CAND_Q = 8.0        # greedy: candidate metric rho_c uses lam / CAND_Q
CAND_D = 30         # greedy: extra candidates = nearest data points under rho
CHUNK_GREEDY = 50_000
GRID_LMAX = 1       # greedy: levels <= GRID_LMAX find candidates by grid lookup (-1 = k-d tree only)
GRID_R = 24         # grid lookup: max spatial offset scanned (px)
GRID_Y = 8          # grid lookup: max time offset scanned (yr)
FIRST_YEAR_PF, LAST_YEAR_PF = 2000, 2017

# Row-0 values for dhps_540 (archive/docs/plan.md, "Verified facts").
EXPECTED_ROW0 = {
    'dhps_540': dict(n_S=493, n_f=534, sigma=2.323, scale=0.2927, time_scale=25.54,
                     tlc=0.1938, Vinv=1.305, beta_0=-2.453, beta_1=-0.001025,
                     beta_2=-0.04883),
}
EXPECTED_NPIX = 890764


# ----------------------------------------------------------------------------
# Timing / memory
# ----------------------------------------------------------------------------
STAGES = []


def peak_mem_gb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024 ** 2


@contextmanager
def stage(name, verbose=True):
    t0 = time.perf_counter()
    yield
    dt = time.perf_counter() - t0
    STAGES.append((name, dt, peak_mem_gb()))
    if verbose:
        print('  [%-38s] %8.1f s   peak RSS %.2f GB' % (name, dt, peak_mem_gb()), flush=True)


def print_summary():
    print('\nStage summary (peak RSS is cumulative max):')
    tot = 0.0
    for name, dt, mem in STAGES:
        tot += dt
        print('  %-40s %9.1f s   %6.2f GB' % (name, dt, mem))
    print('  %-40s %9.1f s' % ('TOTAL', tot))


# ----------------------------------------------------------------------------
# Inputs
# ----------------------------------------------------------------------------
TRACE_THIN = 20   # draws are every TRACE_THIN-th saved trace row


def draw_row(draw):
    """Trace row (0-based row of chain0/PyMCsamples) of draw `draw` (1-based)."""
    assert draw >= 1, 'draws are numbered from 1'
    return TRACE_THIN * (draw - 1)


PARAM_FIELDS = ['sigma', 'scale', 'time_scale', 'tlc', 'beta_0', 'beta_1', 'beta_2', 'Vinv']


def load_params(codon_dir, sample):
    """Read one row of chain0/PyMCsamples (read-only)."""
    with tables.open_file(os.path.join(codon_dir, 'res_db.hdf5'), 'r') as h5:
        row = h5.root.chain0.PyMCsamples[sample]
    out = {k: float(row[k]) for k in PARAM_FIELDS}   # Vinv: recorded only, unused
    out['S_f_eval'] = np.array(row['S_f_eval'], dtype=float)
    out['f_expanded'] = np.array(row['f_expanded'], dtype=float)
    return out


def load_data(codon_dir):
    with open(os.path.join(codon_dir, 'Replot_dict.pck'), 'rb') as f:
        d = pickle.load(f)
    return d['data']


def unique_mesh(data):
    """Exactly as model.make_model."""
    from utils import Unique_ST_points
    data_mesh = np.vstack((data['lon'], data['lat'], data['year'])).T
    ui, fi, ti = Unique_ST_points(5. / 6378., 1. / 12, data_mesh)
    return data_mesh[ui], ui, fi


def check_trace_mesh(params, data, mesh_unique, ui, fi, codon_dir, sample):
    S, fe = params['S_f_eval'], params['f_expanded']
    assert len(data['lon']) == len(fe), (len(data['lon']), len(fe))
    assert len(ui) == len(S), (len(ui), len(S))
    assert np.allclose(fe, S[fi]), 'f_expanded != S_f_eval[fi]'
    assert np.all(mesh_unique[:, 2] == np.round(mesh_unique[:, 2])), 'non-integer data years'
    key = os.path.basename(os.path.normpath(codon_dir))
    if sample == 0 and key in EXPECTED_ROW0:
        e = EXPECTED_ROW0[key]
        assert len(S) == e['n_S'] and len(fe) == e['n_f']
        for k in PARAM_FIELDS:
            assert np.isclose(params[k], e[k], rtol=2e-3), (k, params[k], e[k])
    print('  trace/mesh consistency OK: %d data rows, %d unique points' % (len(fe), len(S)))


def load_grid(pf_dir, agg=1):
    """Prediction grid. agg = 1 replicates images_plot_dhps_pf.plot_slices (the
    PfPR raster grid). agg = k > 1 gives the grid of k x k blocks of that raster
    (see coarsen_grid); the fine grid is kept under grid['fine']."""
    import map_utils
    xplot, yplot, Data, _ = map_utils.import_raster('Africa_pfpr_%s' % 2000, pf_dir, type=None)
    data_yp_xp = map_utils.grid_convert(np.ma.masked_array(Data.data, mask=Data.mask),
                                        'y-x+', 'y+x+', validate=True)
    where = np.where(1 - data_yp_xp.mask.astype(np.float32))
    dplot = np.dstack(np.meshgrid(xplot, yplot))[where]
    grid = dict(xplot=xplot, yplot=yplot, data_yp_xp=data_yp_xp,
                rows=where[0], cols=where[1], where=where,
                lon=dplot[:, 0].copy(), lat=dplot[:, 1].copy(),
                cellsize=float(xplot[1] - xplot[0]), agg=1)
    return grid if agg == 1 else coarsen_grid(grid, agg)


def coarsen_grid(fine, k):
    """Grid of k x k blocks of the fine grid, with the blocks anchored at the
    north-west corner of the raster (as aggregate_tif.py: incomplete blocks are
    on the south and east edges). A block is a valid pixel if it contains at
    least one valid fine pixel; its location is the block centre. In the y+x+
    view used here (row 0 = south), fine row r is in block row (r + py) // k
    with py = -ny % k. grid['block'] maps each valid fine pixel to its block
    (index into the valid blocks) and grid['n_fine'] counts them per block."""
    ny, nx = fine['data_yp_xp'].shape
    py = -ny % k
    nyc, nxc = (ny + py) // k, -(-nx // k)
    cs = fine['cellsize']
    R, C = (fine['rows'] + py) // k, fine['cols'] // k
    cnt = np.bincount(R * nxc + C, minlength=nyc * nxc).reshape(nyc, nxc)
    where = np.where(cnt > 0)
    ids = np.full((nyc, nxc), -1, dtype=np.int64)
    ids[where] = np.arange(len(where[0]))
    # xplot / yplot follow the raster files' convention (a cell's coordinate is its
    # lower-left corner, which is also what the fine grid uses as the pixel location),
    # so exported rasters keep the fine raster's north-west origin. A block's location
    # is the mean of the locations of its k x k fine cells.
    xplot = fine['xplot'][0] + k * np.arange(nxc) * cs
    yplot = fine['yplot'][0] + (k * np.arange(nyc) - py) * cs
    dplot = np.dstack(np.meshgrid(xplot, yplot))[where] + (k - 1) / 2. * cs
    return dict(xplot=xplot, yplot=yplot,
                data_yp_xp=np.ma.masked_array(np.zeros((nyc, nxc)), mask=cnt == 0),
                rows=where[0], cols=where[1], where=where,
                lon=dplot[:, 0].copy(), lat=dplot[:, 1].copy(), cellsize=k * cs, agg=k,
                fine=fine, block=ids[R, C], n_fine=cnt[where])


def block_mean(grid, v, ok=None):
    """Mean of the fine-pixel values v (in grid['fine']['where'] order) over
    each valid block of an aggregated grid, using only the fine pixels with
    ok = True (default all). Returns (mean, number of pixels used); the mean is
    NaN where no pixel is used. Identity on a fine grid."""
    if grid['agg'] == 1:
        n = np.ones(len(v), dtype=np.int64) if ok is None else ok.astype(np.int64)
        return np.where(n > 0, v, np.nan), n
    nb = len(grid['rows'])
    w = np.ones(len(v)) if ok is None else ok.astype(float)
    n = np.bincount(grid['block'], weights=w, minlength=nb)
    s = np.bincount(grid['block'], weights=np.where(w > 0, v, 0.0), minlength=nb)
    with np.errstate(invalid='ignore', divide='ignore'):
        return s / n, n.astype(np.int64)


def load_pf(pf_dir, yr, grid):
    """PfPR covariate of year yr (clamped to the available years) at the grid's
    valid pixels; on an aggregated grid, the mean over each block's valid fine
    pixels."""
    import map_utils
    where = grid['fine']['where'] if grid['agg'] > 1 else grid['where']
    jt = min(max(yr, FIRST_YEAR_PF), LAST_YEAR_PF)
    _, _, Data_pf, _ = map_utils.import_raster('Africa_pfpr_%s' % jt, pf_dir, type=None)
    pf = map_utils.grid_convert(Data_pf.data, 'y-x+', 'y+x+', validate=True)[where]
    pfmask = map_utils.grid_convert(np.ma.getmaskarray(Data_pf), 'y-x+', 'y+x+', validate=True)[where]
    assert not pfmask.any() and not np.any(pf == -9999), 'NODATA in pf %d at valid pixels' % jt
    pf = pf.astype(float)
    if grid['agg'] > 1:
        pf, n = block_mean(grid, pf)
        assert np.array_equal(n, grid['n_fine'])
    return pf


# ----------------------------------------------------------------------------
# Model setup
# ----------------------------------------------------------------------------
def setup_model(codon_dir, sample, years, table_h=2e-5):
    params = load_params(codon_dir, sample)
    data = load_data(codon_dir)
    mesh_unique, ui, fi = unique_mesh(data)
    check_trace_mesh(params, data, mesh_unique, ui, fi, codon_dir, sample)
    cov = vc.STCov(params['sigma'], params['scale'], params['time_scale'], params['tlc'])
    lo, hi = years
    T_d = mesh_unique[:, 2].astype(float)
    dt_max = int(max(abs(hi - T_d.min()), abs(T_d.max() - lo), hi - lo, T_d.max() - T_d.min()))
    cov.build_table(dt_max, h=table_h)
    U_d = np.ascontiguousarray(vc.unit_vectors(mesh_unique[:, 0], mesh_unique[:, 1]))
    lam = cov.lam()
    return dict(params=params, data=data, mesh_unique=mesh_unique, cov=cov, U_d=U_d, T_d=T_d,
                x_d=params['S_f_eval'] - params['beta_0'], lam=lam,
                E_d=np.hstack([U_d, lam * T_d[:, None]]))


# ----------------------------------------------------------------------------
# Ordering: approximate maximin in rho via a space-time grid hierarchy
# ----------------------------------------------------------------------------
def _tz(a, cap):
    """Number of trailing zero bits, capped; tz(0) = cap."""
    a = np.asarray(a, dtype=np.int64)
    out = np.full(a.shape, cap, dtype=np.int64)
    nz = a != 0
    low = a[nz] & -a[nz]
    out[nz] = np.minimum(np.round(np.log2(low)).astype(np.int64), cap)
    return out


def level_t_offset(lam, cellsize):
    """l_t = round(log2(lam / cellsize)): one year is ~2^l_t pixels under rho."""
    return int(max(0, round(np.log2(lam / cellsize))))


def point_levels(rows, cols, taus, l_t, l_max=L_MAX):
    """Level of (pixel i, year tau) for all pixels x taus, flattened as
    q = k * n_pix + i (k = index into taus). Largest l <= l_max with 2^l | r,
    2^l | c and s_t(l) = 2^max(0, l - l_t) | tau."""
    lev_s = np.minimum(_tz(rows, l_max), _tz(cols, l_max))            # (n_pix,)
    lev_t = np.minimum(l_t + _tz(taus, l_max), l_max)                  # (n_t,)
    return np.minimum(lev_t[:, None], lev_s[None, :]).astype(np.int8).ravel()


def maximin_order(rows, cols, taus, l_t, rng, l_max=L_MAX):
    """Returns pix[rank], tau[rank] (int32, int16) and level[rank] (int8):
    descending level, uniformly random within level."""
    n_pix = len(rows)
    lev = point_levels(rows, cols, taus, l_t, l_max)
    key = rng.random(len(lev))
    order = np.lexsort((key, -lev))
    del key
    pix = (order % n_pix).astype(np.int32)
    tau = np.asarray(taus, dtype=np.int16)[order // n_pix]
    return pix, tau, lev[order]


def embed(U_pix, pix, tau, lam):
    """4D embedding (u, lam * year) of raster points given by rank arrays."""
    E = np.empty((len(pix), 4))
    E[:, :3] = U_pix[pix]
    E[:, 3] = lam * (BASE_YEAR + tau.astype(float))
    return E


# ----------------------------------------------------------------------------
# Conditioning sets: m nearest previously-ordered points under rho
# ----------------------------------------------------------------------------
def merge_nearest(idx_blocks, dist_blocks, m):
    """Row-wise union of candidate blocks (index -1 / dist inf = empty),
    de-duplicated, keeping the m nearest. Returns (n, m) indices, -1 padded."""
    I = np.hstack(idx_blocks)
    D = np.hstack(dist_blocks)
    o = np.lexsort((I, D), axis=-1)
    I = np.take_along_axis(I, o, axis=1)
    D = np.take_along_axis(D, o, axis=1)
    dup = np.zeros(I.shape, dtype=bool)
    dup[:, 1:] = (I[:, 1:] == I[:, :-1]) & (I[:, 1:] >= 0)
    if dup.any():
        D[dup] = np.inf
        I[dup] = -1
        o = np.argsort(D, axis=1, kind='stable')
        I = np.take_along_axis(I, o, axis=1)
    I = I[:, :m]
    if I.shape[1] < m:
        I = np.hstack([I, np.full((len(I), m - I.shape[1]), -1, dtype=I.dtype)])
    return np.ascontiguousarray(I)


def neighbours_chunk(E_chunk, ranks, tree_le, tree_lt, start, data_tree, Nd, m, workers=_NCPU,
                     k_le=None, always_topup=False):
    """N(j) (global indices: data 0..Nd-1, raster Nd + rank) for the raster
    points with the given ranks, all in one level whose ranks start at `start`.
    tree_le: tree over ranks [0, end of this level); tree_lt: over [0, start).
    k_le: number of candidates queried from tree_le (default 3m+1);
    always_topup: query the m nearest coarser points for every point."""
    n = len(ranks)
    k = min(3 * m + 1 if k_le is None else k_le, tree_le.n)
    d, i = tree_le.query(E_chunk, k=k, workers=workers)
    d = d.reshape(n, k)
    i = i.reshape(n, k)
    valid = i < ranks[:, None]
    nvalid = valid.sum(1)
    i = np.where(valid, i + Nd, -1)
    d = np.where(valid, d, np.inf)
    idx_blocks, dist_blocks = [i], [d]
    # top up from the strictly coarser levels where short
    if always_topup:
        short = np.arange(n)
    else:
        short = np.nonzero(nvalid < np.minimum(m, ranks))[0]
    n_topup = len(short)
    if n_topup and tree_lt is not None:
        kc = min(m, start)
        dc, ic = tree_lt.query(E_chunk[short], k=kc, workers=workers)
        Ic = np.full((n, kc), -1, dtype=np.int64)
        Dc = np.full((n, kc), np.inf)
        Ic[short] = ic.reshape(len(short), kc) + Nd
        Dc[short] = dc.reshape(len(short), kc)
        idx_blocks.append(Ic)
        dist_blocks.append(Dc)
    kd = min(m, Nd)
    dd, idd = data_tree.query(E_chunk, k=kd, workers=workers)
    idx_blocks.append(idd.reshape(n, kd).astype(np.int64))
    dist_blocks.append(dd.reshape(n, kd))
    return merge_nearest(idx_blocks, dist_blocks, m), n_topup


# ----------------------------------------------------------------------------
# numba kernels
# ----------------------------------------------------------------------------
@numba.njit(cache=True, inline='always')
def _coords(g, Nd, pix, tau, U_pix, U_d, T_d):
    if g < Nd:
        return U_d[g, 0], U_d[g, 1], U_d[g, 2], T_d[g]
    r = g - Nd
    i = pix[r]
    return U_pix[i, 0], U_pix[i, 1], U_pix[i, 2], 1990.0 + tau[r]


@numba.njit(cache=True, parallel=True)
def coeffs_chunk(nbr, g0, Nd, pix, tau, U_pix, U_d, T_d, sigma2, scale, tab, h, jitter, B, s2):
    """For the points with global index g0 + p: B[p] = K_NN^{-1} k and
    s2[p] = C(j,j) - k.B[p]. Returns the number of non-positive pivots /
    variances (must be 0)."""
    n, M = nbr.shape
    nbad = 0
    for p in numba.prange(n):
        jx, jy, jz, jt = _coords(g0 + p, Nd, pix, tau, U_pix, U_d, T_d)
        cx = np.empty(M)
        cy = np.empty(M)
        cz = np.empty(M)
        ct = np.empty(M)
        ok = np.empty(M, dtype=np.bool_)
        for a in range(M):
            g = nbr[p, a]
            ok[a] = g >= 0
            if ok[a]:
                cx[a], cy[a], cz[a], ct[a] = _coords(g, Nd, pix, tau, U_pix, U_d, T_d)
        L = np.zeros((M, M))
        kv = np.zeros(M)
        for a in range(M):
            if not ok[a]:
                L[a, a] = 1.0
                continue
            kv[a] = vc.cov_nb(cx[a], cy[a], cz[a], ct[a], jx, jy, jz, jt, sigma2, scale, tab, h)
            L[a, a] = sigma2 + jitter
            for b in range(a):
                if ok[b]:
                    L[a, b] = vc.cov_nb(cx[a], cy[a], cz[a], ct[a], cx[b], cy[b], cz[b], ct[b],
                                        sigma2, scale, tab, h)
        # Cholesky in place (lower)
        bad = False
        for j in range(M):
            s = L[j, j]
            for l in range(j):
                s -= L[j, l] * L[j, l]
            if s <= 0.0:
                bad = True
                s = 1e-300
            d = np.sqrt(s)
            L[j, j] = d
            for i in range(j + 1, M):
                s = L[i, j]
                for l in range(j):
                    s -= L[i, l] * L[j, l]
                L[i, j] = s / d
        # forward: L y = k
        y = np.empty(M)
        for i in range(M):
            s = kv[i]
            for l in range(i):
                s -= L[i, l] * y[l]
            y[i] = s / L[i, i]
        # back: L^T b = y
        for i in range(M - 1, -1, -1):
            s = y[i]
            for l in range(i + 1, M):
                s -= L[l, i] * B[p, l]
            B[p, i] = s / L[i, i]
        v = sigma2
        for i in range(M):
            v -= y[i] * y[i]
        s2[p] = v
        if bad or v <= 0.0:
            nbad += 1
    return nbad


@numba.njit(cache=True, parallel=True)
def greedy_chunk(cand, g0, Nd, pix, tau, U_pix, U_d, T_d, sigma2, scale, tab, h, jitter, m, out):
    """Greedy conditional selection: for the point with global index g0 + p,
    out[p] = m of the candidates cand[p] (-1 = empty) chosen one at a time to
    maximise the reduction in Var(x_j | chosen), i.e. argmax Cov(x_j, x_c |
    chosen)^2 / Var(x_c | chosen), via an incrementally built Cholesky factor."""
    n, C = cand.shape
    thr = 1e-10 * sigma2
    for p in numba.prange(n):
        for s in range(m):
            out[p, s] = -1
        jx, jy, jz, jt = _coords(g0 + p, Nd, pix, tau, U_pix, U_d, T_d)
        idx = np.empty(C, dtype=np.int64)
        cx = np.empty(C)
        cy = np.empty(C)
        cz = np.empty(C)
        ct = np.empty(C)
        nc = 0
        for a in range(C):
            g = cand[p, a]
            if g >= 0:
                idx[nc] = g
                cx[nc], cy[nc], cz[nc], ct[nc] = _coords(g, Nd, pix, tau, U_pix, U_d, T_d)
                nc += 1
        d = np.empty(nc)
        cc = np.empty(nc)
        taken = np.zeros(nc, dtype=np.bool_)
        for a in range(nc):
            cc[a] = vc.cov_nb(cx[a], cy[a], cz[a], ct[a], jx, jy, jz, jt, sigma2, scale, tab, h)
            d[a] = sigma2 + jitter
        V = np.zeros((nc, m))
        for s in range(min(m, nc)):
            best = -1.0
            bi = -1
            for a in range(nc):
                if not taken[a] and d[a] > thr:
                    sc = cc[a] * cc[a] / d[a]
                    if sc > best:
                        best = sc
                        bi = a
            if bi < 0:
                break
            taken[bi] = True
            out[p, s] = idx[bi]
            sd = np.sqrt(d[bi])
            w = cc[bi] / sd
            for a in range(nc):
                if taken[a] and a != bi:
                    continue
                if a == bi:
                    col = sigma2 + jitter
                else:
                    col = vc.cov_nb(cx[a], cy[a], cz[a], ct[a], cx[bi], cy[bi], cz[bi], ct[bi],
                                    sigma2, scale, tab, h)
                for l in range(s):
                    col -= V[a, l] * V[bi, l]
                v = col / sd
                V[a, s] = v
                d[a] -= v * v
                cc[a] -= v * w


@numba.njit(cache=True, inline='always')
def _heap_push(hd, hi, size, K, dist, g):
    """Bounded max-heap of the K smallest distances (root = largest)."""
    if size < K:
        a = size
        size += 1
    elif dist < hd[0]:
        # replace root, sift down
        a = 0
        while True:
            l = 2 * a + 1
            if l >= K:
                break
            r = l + 1
            c = l if (r >= K or hd[l] >= hd[r]) else r
            if hd[c] <= dist:
                break
            hd[a] = hd[c]
            hi[a] = hi[c]
            a = c
        hd[a] = dist
        hi[a] = g
        return size
    else:
        return size
    # sift up
    while a > 0:
        par = (a - 1) // 2
        if hd[par] >= dist:
            break
        hd[a] = hd[par]
        hi[a] = hi[par]
        a = par
    hd[a] = dist
    hi[a] = g
    return size


@numba.njit(cache=True, parallel=True)
def grid_cand_chunk(c0, Nd, pix, tau, rows, cols, R, k0, E, Ed, offs, lb, out, ok):
    """Candidates for ranks c0 + p: the K = out.shape[1] nearest predecessors
    (raster ranks < c0 + p, plus all data) under the Euclidean metric of E / Ed.
    Raster points are found through the rank table R[year, row, col] (-1 = none)
    by scanning offsets in increasing lower bound lb; the scan stops once
    lb > the current K-th distance, which certifies the result (ok[p] = True).
    Points whose scan exhausts the offsets get ok[p] = False."""
    n, K = out.shape
    nk, nr, ncl = R.shape
    n_off = offs.shape[0]
    n_d = Ed.shape[0]
    for p in numba.prange(n):
        j = c0 + p
        i = pix[j]
        rj = rows[i]
        cj = cols[i]
        kj = tau[j] - k0
        e0, e1, e2, e3 = E[j, 0], E[j, 1], E[j, 2], E[j, 3]
        hd = np.empty(K)
        hi = np.empty(K, dtype=np.int64)
        size = 0
        done = False
        for o in range(n_off):
            if size == K and lb[o] > hd[0]:
                done = True
                break
            r = rj + offs[o, 0]
            c = cj + offs[o, 1]
            k = kj + offs[o, 2]
            if r < 0 or r >= nr or c < 0 or c >= ncl or k < 0 or k >= nk:
                continue
            q = R[k, r, c]
            if q < 0 or q >= j:
                continue
            d0 = E[q, 0] - e0
            d1 = E[q, 1] - e1
            d2 = E[q, 2] - e2
            d3 = E[q, 3] - e3
            size = _heap_push(hd, hi, size, K, np.sqrt(d0 * d0 + d1 * d1 + d2 * d2 + d3 * d3), Nd + q)
        for a in range(n_d):
            d0 = Ed[a, 0] - e0
            d1 = Ed[a, 1] - e1
            d2 = Ed[a, 2] - e2
            d3 = Ed[a, 3] - e3
            size = _heap_push(hd, hi, size, K, np.sqrt(d0 * d0 + d1 * d1 + d2 * d2 + d3 * d3), a)
        for a in range(size):
            out[p, a] = hi[a]
        for a in range(size, K):
            out[p, a] = -1
        ok[p] = done


@numba.njit(cache=True, parallel=True)
def stencil_chunk(c0, Nd, pix, tau, rows, cols, R, k0, offs, out):
    """Fixed-design conditioning sets: for rank c0 + p, the first m = out.shape[1]
    predecessors (rank < c0 + p) met when walking the ranked offset list offs
    (drow, dcol, dyear) through the rank table R; padded with -1."""
    n, m = out.shape
    nk, nr, ncl = R.shape
    n_off = offs.shape[0]
    for p in numba.prange(n):
        j = c0 + p
        i = pix[j]
        rj = rows[i]
        cj = cols[i]
        kj = tau[j] - k0
        s = 0
        for o in range(n_off):
            r = rj + offs[o, 0]
            c = cj + offs[o, 1]
            k = kj + offs[o, 2]
            if r < 0 or r >= nr or c < 0 or c >= ncl or k < 0 or k >= nk:
                continue
            q = R[k, r, c]
            if q < 0 or q >= j:
                continue
            out[p, s] = Nd + q
            s += 1
            if s == m:
                break
        for a in range(s, m):
            out[p, a] = -1


def grid_offsets(cell_r, cell_c, lat_abs_max, lam_nb, R_px=GRID_R, Y=GRID_Y):
    """Offsets (drow, dcol, dyear), sorted by a lower bound on the embedded
    distance: chord >= (1 - 1e-4) * sqrt(dphi^2 + cos^2(lat_max) dlon^2) for
    offsets this small, time coordinate exact."""
    dr, dc, dk = np.meshgrid(np.arange(-R_px, R_px + 1), np.arange(-R_px, R_px + 1),
                             np.arange(-Y, Y + 1), indexing='ij')
    offs = np.stack([dr.ravel(), dc.ravel(), dk.ravel()], 1)
    offs = offs[np.any(offs != 0, axis=1)]
    cmin = np.cos(min(lat_abs_max + R_px * cell_r, np.pi / 2))
    lb = (1 - 1e-4) * np.sqrt((offs[:, 0] * cell_r) ** 2 + (cmin * offs[:, 1] * cell_c) ** 2
                              + (offs[:, 2] * lam_nb) ** 2)
    o = np.argsort(lb, kind='stable')
    return np.ascontiguousarray(offs[o].astype(np.int64)), np.ascontiguousarray(lb[o])


@numba.njit(cache=True)
def pass_chunk(x, g0, nbr, B, s, z):
    """x[g0+p] = B[p] . x[nbr[p]] + s[p]*z[p], sequentially in p."""
    n, M = nbr.shape
    for p in range(n):
        acc = 0.0
        for a in range(M):
            g = nbr[p, a]
            if g >= 0:
                acc += B[p, a] * x[g]
        x[g0 + p] = acc + s[p] * z[p]


# ----------------------------------------------------------------------------
# Core: ordering, conditioning sets, coefficients and passes
# ----------------------------------------------------------------------------
def run_vecchia(md, rows, cols, lon, lat, years, m, rng_order, rng_noise=None,
                collect=False, chunk=None, cellsize=None, verbose=True,
                select=SELECT, cand=CAND_C, cand_q=CAND_Q, cand_d=CAND_D, grid_lmax=GRID_LMAX,
                stencil=None, stencil_d=0, reuse=None, nbr_out=None):
    """Vecchia draw (if rng_noise is given) and z = 0 mean over the raster
    points pixels x years. Returns dict with rank arrays pix/tau, x (draw) and
    xm (mean), indexed by global index (data first), and, if collect, the
    per-chunk (g0, nbr, B, s2) for building B and S.

    select='nearest': N(j) = m nearest predecessors under rho.
    select='greedy': N(j) = m of the max(cand, m) nearest predecessors under
    rho_c (time scaled by lam / cand_q), plus the cand_d nearest data points
    under rho, chosen by greedy conditional selection (greedy_chunk).
    For levels <= grid_lmax the candidate pool is found by grid lookup
    (grid_cand_chunk; exact, k-d tree fallback where not certified).
    stencil: optional {level: ranked offsets (n, 3)}; for those levels N(j) is
    the first m - stencil_d predecessors along the ranked offsets (stencil_chunk)
    plus the stencil_d nearest data points under rho; no greedy.
    reuse: dict(pix, tau, lev, nbr) from an earlier run (nbr: (N, m) global
    indices by rank, sliceable by rank, e.g. an NbrStore); skips ordering and
    neighbour selection, so only coefficients and passes use this md's covariance.
    nbr_out: where to write the conditioning sets by rank (nbr_out[c0:c1] = nbr):
    an array, or a callable f(pix, tau, lev) returning one (e.g. an NbrStore)."""
    assert select in ('greedy', 'nearest'), select
    greedy = select == 'greedy'
    if chunk is None:
        chunk = CHUNK_GREEDY if greedy else CHUNK
    n_cand = max(cand, m) if greedy else m
    years = np.asarray(years)
    taus = years - BASE_YEAR
    cov = md['cov']
    sigma2, scale, tab, h = cov.nb_args()
    lam = md['lam']
    Nd = len(md['T_d'])
    U_pix = np.ascontiguousarray(vc.unit_vectors(lon, lat))
    if cellsize is None:
        cellsize = float(np.median(np.diff(np.unique(lon))))
    l_t = level_t_offset(lam, cellsize)

    t0 = time.perf_counter()
    if reuse is not None:
        pix, tau, lev = reuse['pix'], reuse['tau'], reuse['lev']
        nbr_all = reuse['nbr']
        assert nbr_all.shape == (len(pix), m), (nbr_all.shape, m)
        N = len(pix)
        E = tree_le = tree_lt = None
        stencil, use_grid = {}, False
    else:
        pix, tau, lev = maximin_order(rows, cols, taus, l_t, rng_order)
        N = len(pix)
        lam_nb = lam / cand_q if greedy else lam      # metric for the neighbour search
        E = embed(U_pix, pix, tau, lam_nb)
        data_tree = cKDTree(np.hstack([md['U_d'], lam_nb * md['T_d'][:, None]]))
        data_tree_rho = cKDTree(md['E_d']) if greedy and cand_d > 0 else None
        stencil = stencil or {}
        use_grid = greedy and grid_lmax >= 0
    counts = np.bincount(lev.astype(np.int64), minlength=L_MAX + 1)
    if callable(nbr_out):
        nbr_out = nbr_out(pix, tau, lev)
    if use_grid or stencil:
        # rank table R[year, row, col] over the bounding box of the raster points
        r0, c0_, k0 = int(rows.min()), int(cols.min()), int(taus.min())
        assert np.array_equal(taus, np.arange(k0, k0 + len(taus))), 'years must be consecutive'
        rows_l = np.ascontiguousarray(rows - r0, dtype=np.int64)
        cols_l = np.ascontiguousarray(cols - c0_, dtype=np.int64)
        Rtab = np.full((len(taus), rows_l.max() + 1, cols_l.max() + 1), -1, dtype=np.int32)
        Rtab[tau.astype(np.int64) - k0, rows_l[pix], cols_l[pix]] = np.arange(N, dtype=np.int32)
        ulat = np.unique(lat)
        cell_r = float(np.median(np.diff(ulat))) if len(ulat) > 1 else cellsize
        offs, lb = grid_offsets(cell_r, cellsize, float(np.abs(lat).max()), lam_nb)
        Ed_nb = np.ascontiguousarray(np.hstack([md['U_d'], lam_nb * md['T_d'][:, None]]))
        stencil = {l: np.ascontiguousarray(o, dtype=np.int64) for l, o in stencil.items()}
    t_order = time.perf_counter() - t0
    if verbose:
        print('  l_t = %d; points per level (0..%d): %s; ordering %.1f s'
              % (l_t, L_MAX, counts.tolist(), t_order), flush=True)

    x = np.empty(Nd + N)
    xm = np.empty(Nd + N)
    x[:Nd] = md['x_d']
    xm[:Nd] = md['x_d']
    collected = []
    stats = dict(t_tree=0.0, t_nn=0.0, t_sel=0.0, t_coef=0.0, t_pass=0.0, n_topup=0, n_pad=0,
                 n_grid=0, n_fallback=0,
                 s2_min=np.inf, s2_max=0.0, l_t=l_t, counts=counts)
    jitter = JITTER_REL * sigma2
    tree_lt = None
    for l in range(L_MAX, -1, -1):
        if counts[l] == 0:
            continue
        start = int(counts[l + 1:].sum())
        end = start + int(counts[l])
        t0 = time.perf_counter()
        if reuse is None:
            tree_le = cKDTree(E[:end])
        stats['t_tree'] += time.perf_counter() - t0
        for c0 in range(start, end, chunk):
            c1 = min(c0 + chunk, end)
            ranks = np.arange(c0, c1)
            t0 = time.perf_counter()
            if reuse is not None:
                nbr = nbr_all[c0:c1].astype(np.int64)
                ntop = 0
            elif l in stencil:
                kd = min(stencil_d, Nd)
                nbr = np.empty((c1 - c0, m - kd), dtype=np.int64)
                stencil_chunk(c0, Nd, pix, tau, rows_l, cols_l, Rtab, k0, stencil[l], nbr)
                if kd:
                    Er = E[c0:c1].copy()
                    Er[:, 3] *= cand_q                     # back to the rho metric
                    _, idd = cKDTree(md['E_d']).query(Er, k=kd, workers=_NCPU) if data_tree_rho is None \
                        else data_tree_rho.query(Er, k=kd, workers=_NCPU)
                    nbr = np.hstack([nbr, idd.reshape(c1 - c0, kd).astype(np.int64)])
                ntop = 0
            elif greedy:
                if use_grid and l <= grid_lmax:
                    cnd = np.empty((c1 - c0, n_cand), dtype=np.int64)
                    okg = np.empty(c1 - c0, dtype=np.bool_)
                    grid_cand_chunk(c0, Nd, pix, tau, rows_l, cols_l, Rtab, k0, E, Ed_nb, offs, lb, cnd, okg)
                    fb = np.nonzero(~okg)[0]
                    ntop = 0
                    if len(fb):
                        cnd[fb], ntop = neighbours_chunk(E[c0:c1][fb], ranks[fb], tree_le, tree_lt, start,
                                                         data_tree, Nd, n_cand, k_le=2 * n_cand + 1,
                                                         always_topup=True)
                    stats['n_grid'] += c1 - c0
                    stats['n_fallback'] += len(fb)
                else:
                    cnd, ntop = neighbours_chunk(E[c0:c1], ranks, tree_le, tree_lt, start, data_tree, Nd,
                                                 n_cand, k_le=2 * n_cand + 1, always_topup=True)
                if data_tree_rho is not None:
                    kd = min(cand_d, Nd)
                    Er = E[c0:c1].copy()
                    Er[:, 3] *= cand_q                     # back to the rho metric
                    _, idd = data_tree_rho.query(Er, k=kd, workers=_NCPU)
                    cnd = np.hstack([cnd, idd.reshape(c1 - c0, kd).astype(cnd.dtype)])
                ts = time.perf_counter()
                nbr = np.empty((c1 - c0, m), dtype=np.int64)
                greedy_chunk(cnd, Nd + c0, Nd, pix, tau, U_pix, md['U_d'], md['T_d'],
                             sigma2, scale, tab, h, jitter, m, nbr)
                del cnd
                stats['t_sel'] += time.perf_counter() - ts
            else:
                nbr, ntop = neighbours_chunk(E[c0:c1], ranks, tree_le, tree_lt, start, data_tree, Nd, m)
            t1 = time.perf_counter()
            B = np.zeros(nbr.shape)
            s2 = np.empty(c1 - c0)
            nbad = coeffs_chunk(nbr, Nd + c0, Nd, pix, tau, U_pix, md['U_d'], md['T_d'],
                                sigma2, scale, tab, h, jitter, B, s2)
            assert nbad == 0, '%d non-positive pivots/variances (ranks %d-%d)' % (nbad, c0, c1)
            t2 = time.perf_counter()
            s = np.sqrt(s2)
            if rng_noise is not None:
                pass_chunk(x, Nd + c0, nbr, B, s, rng_noise.standard_normal(c1 - c0))
            pass_chunk(xm, Nd + c0, nbr, B, s, np.zeros(c1 - c0))
            t3 = time.perf_counter()
            stats['t_nn'] += t1 - t0
            stats['t_coef'] += t2 - t1
            stats['t_pass'] += t3 - t2
            stats['n_topup'] += ntop
            stats['n_pad'] += int((nbr < 0).sum())
            stats['s2_min'] = min(stats['s2_min'], s2.min() / sigma2)
            stats['s2_max'] = max(stats['s2_max'], s2.max() / sigma2)
            if collect:
                collected.append((Nd + c0, nbr, B, s2))
            if nbr_out is not None:
                nbr_out[c0:c1] = nbr
            if verbose and (c1 - c0) >= chunk // 2:
                print('    level %d ranks %d-%d: nn+select %.1f s, coeffs %.1f s, pass %.1f s'
                      % (l, c0, c1, t1 - t0, t2 - t1, t3 - t2), flush=True)
        tree_lt = tree_le
    del tree_lt, tree_le, E
    if use_grid or stencil:
        del Rtab
    if verbose:
        print('  select=%s (m=%d, candidates %d, lam/%g); trees %.1f s, neighbours %.1f s'
              ' (of which greedy selection %.1f s), coefficients %.1f s, passes %.1f s; '
              'top-ups %d, padded entries %d, s^2/sigma^2 in [%.2e, %.3f]; '
              'grid lookup for %d points (%d k-d tree fallbacks)'
              % (select, m, n_cand, cand_q if greedy else 1, stats['t_tree'], stats['t_nn'], stats['t_sel'],
                 stats['t_coef'], stats['t_pass'], stats['n_topup'],
                 stats['n_pad'], stats['s2_min'], stats['s2_max'], stats['n_grid'],
                 stats['n_fallback']), flush=True)
    return dict(pix=pix, tau=tau, lev=lev, x=x if rng_noise is not None else None, xm=xm,
                collected=collected, stats=stats, Nd=Nd, t_order=t_order, nbr=nbr_out)


class NbrStore:
    """Conditioning sets on disk: <dir>/nbr_<year>.npy, one (n_points_in_year, m)
    int32 array per target year (rows in rank order within that year), plus
    <dir>/order.npz (pix, tau, lev by rank, and metadata). Indexed by rank
    slices, store[c0:c1] (read) / store[c0:c1] = nbr (write), via positioned
    file reads/writes (os.pread/os.pwrite, not memory maps), so neither the
    (N, m) array nor its pages count towards the process's memory."""

    def __init__(self, path, pix, tau, lev, years, m, mode, meta=None):
        from numpy.lib.format import open_memmap
        self.path, self.m, self.N = path, m, len(pix)
        self.years = np.asarray(years)
        k = tau.astype(np.int64) - (self.years[0] - BASE_YEAR)
        assert k.min() >= 0 and k.max() < len(self.years)
        cnt = np.bincount(k, minlength=len(self.years))
        order = np.argsort(k, kind='stable')
        pos = np.empty(self.N, dtype=np.int64)
        pos[order] = np.arange(self.N) - np.repeat(np.cumsum(cnt) - cnt, cnt)
        del order
        self.k = k.astype(np.int16)
        self.pos = pos.astype(np.int32)
        if mode == 'w':
            os.makedirs(path, exist_ok=True)
            np.savez(os.path.join(path, 'order.npz'), pix=pix, tau=tau, lev=lev, years=self.years, m=m,
                     **(meta or {}))
        self.fd, self.off = [], []
        for y, c in zip(self.years, cnt):
            fn = os.path.join(path, 'nbr_%d.npy' % y)
            # create (header + zero-filled data) or validate the header; keep only the data offset
            a = open_memmap(fn, mode='w+' if mode == 'w' else 'r', dtype=np.int32, shape=(int(c), m))                 if mode == 'w' else open_memmap(fn, mode='r')
            assert a.shape == (int(c), m) and a.dtype == np.int32, (fn, a.shape, a.dtype)
            self.off.append(a.offset)
            del a
            self.fd.append(os.open(fn, os.O_RDWR if mode == 'w' else os.O_RDONLY))
        self.rowbytes = 4 * m

    @property
    def shape(self):
        return (self.N, self.m)

    def _parts(self, sl):
        c0, c1, step = sl.indices(self.N)
        assert step == 1
        k = self.k[c0:c1]
        p = self.pos[c0:c1]
        for kk in np.unique(k):
            sel = np.nonzero(k == kk)[0]
            a, b = int(p[sel[0]]), int(p[sel[-1]]) + 1
            assert b - a == len(sel)
            yield kk, sel, a, b

    def __getitem__(self, sl):
        out = np.empty((len(range(*sl.indices(self.N))), self.m), dtype=np.int64)
        for kk, sel, a, b in self._parts(sl):
            nb = (b - a) * self.rowbytes
            buf = os.pread(self.fd[kk], nb, self.off[kk] + a * self.rowbytes)
            assert len(buf) == nb
            out[sel] = np.frombuffer(buf, dtype='<i4').reshape(b - a, self.m)
        return out

    def __setitem__(self, sl, nbr):
        for kk, sel, a, b in self._parts(sl):
            buf = np.ascontiguousarray(nbr[sel], dtype='<i4').tobytes()
            assert os.pwrite(self.fd[kk], buf, self.off[kk] + a * self.rowbytes) == len(buf)

    def flush(self):
        for fd in self.fd:
            os.fsync(fd)

    def close(self):
        for fd in self.fd:
            os.close(fd)
        self.fd = []

    @classmethod
    def writer(cls, path, years, m, meta):
        """Callable for run_vecchia(nbr_out=...)."""
        return lambda pix, tau, lev: cls(path, pix, tau, lev, years, m, 'w', meta)

    @classmethod
    def load(cls, path):
        """Returns (reuse dict for run_vecchia, metadata dict)."""
        z = np.load(os.path.join(path, 'order.npz'))
        meta = {k: z[k] for k in z.files if k not in ('pix', 'tau', 'lev')}
        pix, tau, lev = z['pix'], z['tau'], z['lev']
        store = cls(path, pix, tau, lev, z['years'], int(z['m']), 'r')
        return dict(pix=pix, tau=tau, lev=lev, nbr=store), meta


def to_grid(v, res, n_pix, years):
    """Scatter raster part of a global-index vector to (n_years, n_pix)."""
    out = np.empty((len(years), n_pix))
    out[res['tau'] - (years[0] - BASE_YEAR), res['pix']] = v[res['Nd']:]
    return out


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--codon-dir', default='dhps_540')
    ap.add_argument('--pf-dir', default='2019_Global_PfPR')
    ap.add_argument('--out-dir', default='vecchia_out')
    ap.add_argument('--draw', type=int, default=1, help='draw k >= 1: uses trace row TRACE_THIN * (k - 1)')
    ap.add_argument('--seed', type=int, default=20240101)
    ap.add_argument('--m', type=int, default=30, help='conditioning-set size')
    ap.add_argument('--years', type=int, nargs=2, default=[1990, 2020])
    ap.add_argument('--select', choices=['greedy', 'nearest'], default=SELECT,
                    help='conditioning-set rule (default %(default)s)')
    ap.add_argument('--cand', type=int, default=CAND_C, help='greedy: candidate pool size')
    ap.add_argument('--cand-q', type=float, default=CAND_Q, help='greedy: candidate metric uses lam/cand_q')
    ap.add_argument('--cand-d', type=int, default=CAND_D, help='greedy: extra nearest-data candidates')
    ap.add_argument('--grid-lmax', type=int, default=GRID_LMAX,
                    help='greedy: levels <= this use grid lookup for candidates (-1 = k-d tree only)')
    ap.add_argument('--agg', type=int, default=1,
                    help='draw on the grid of AGG x AGG blocks of the PfPR raster, with PfPR averaged over '
                         'each block (default 1: the PfPR raster grid itself)')
    ap.add_argument('--no-tif', action='store_true', help='skip GeoTIFF/PNG output')
    ap.add_argument('--save-nbr', default=None,
                    help='directory to save the ordering + conditioning sets (one .npy per year)')
    ap.add_argument('--reuse-nbr', default=None,
                    help='directory of saved ordering + conditioning sets to reuse (skips selection)')
    args = ap.parse_args(argv)
    assert not (args.save_nbr and args.reuse_nbr), 'use only one of --save-nbr / --reuse-nbr'

    numba.set_num_threads(min(_NCPU, numba.config.NUMBA_NUM_THREADS))
    years = np.arange(args.years[0], args.years[1] + 1)
    nY = len(years)
    row = draw_row(args.draw)
    tag = 's%d' % args.draw
    # output layout: <out-dir>/npz/, <out-dir>/tif/<tag>/; panels in imgs/<out-dir name>/
    npz_dir = os.path.join(args.out_dir, 'npz')
    tif_dir = os.path.join(args.out_dir, 'tif', tag)
    png_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'imgs',
                           os.path.basename(os.path.normpath(args.out_dir)))
    for d in (npz_dir, tif_dir, png_dir):
        os.makedirs(d, exist_ok=True)
    print('Vecchia joint draw: %s draw %d (trace row %d), years %d-%d, m=%d, agg=%d, seed %d, %d threads'
          % (args.codon_dir, args.draw, row, years[0], years[-1], args.m, args.agg, args.seed,
             numba.get_num_threads()), flush=True)
    # ordering depends on the seed only (shared when sets are reused); noise on (seed, trace row)
    ss_order = np.random.SeedSequence(args.seed).spawn(2)[0]
    ss_noise = np.random.SeedSequence([args.seed, row])

    with stage('trace + mesh + covariance table'):
        md = setup_model(args.codon_dir, row, (years[0], years[-1]))
        P = md['params']
        print('  lambda = %.6g rad/yr (%.1f km/yr); table dt 0..%d, h=%g'
              % (md['lam'], md['lam'] * 6378, md['cov'].tab.shape[0] - 1, md['cov'].tab_h))

    with stage('grid'):
        grid = load_grid(args.pf_dir, args.agg)
        Npix = len(grid['rows'])
        print('  %d valid pixels, %d space-time points' % (Npix, Npix * nY))
        if args.agg > 1:
            nf = grid['n_fine']
            print('  %dx%d blocks of %d fine pixels; %d blocks (%.1f%%) are incomplete'
                  % (args.agg, args.agg, len(grid['block']), int((nf < args.agg ** 2).sum()),
                     100. * (nf < args.agg ** 2).mean()))
        assert len(grid['fine']['rows'] if args.agg > 1 else grid['rows']) == EXPECTED_NPIX

    reuse, nbr_out, nbr_meta = None, None, {}
    if args.reuse_nbr:
        reuse, nbr_meta = NbrStore.load(args.reuse_nbr)
        for k, v in (('m', args.m), ('codon_dir', args.codon_dir), ('n_pix', Npix), ('n_data', len(md['T_d'])),
                     ('agg', args.agg)):
            assert str(nbr_meta[k]) == str(v), 'reused sets have %s=%s, this run %s' % (k, nbr_meta[k], v)
        assert np.array_equal(nbr_meta['years'], years)
        print('  reusing ordering + conditioning sets from %s (selected with draw %d, l_t %d)'
              % (args.reuse_nbr, int(nbr_meta['sample']) // TRACE_THIN + 1, int(nbr_meta['l_t'])), flush=True)
    elif args.save_nbr:
        l_t0 = level_t_offset(md['lam'], grid['cellsize'])
        nbr_out = NbrStore.writer(args.save_nbr, years, args.m, dict(
            sample=row, draw=args.draw, seed=args.seed, codon_dir=args.codon_dir, n_pix=Npix, n_data=len(md['T_d']),
            agg=args.agg, l_t=l_t0, select=args.select, cand=args.cand, cand_q=args.cand_q, cand_d=args.cand_d))

    with stage('ordering, neighbours, coefficients, passes'):
        res = run_vecchia(md, grid['rows'], grid['cols'], grid['lon'], grid['lat'], years, args.m,
                          np.random.default_rng(ss_order), np.random.default_rng(ss_noise),
                          cellsize=grid['cellsize'], select=args.select, cand=args.cand, cand_q=args.cand_q,
                          cand_d=args.cand_d, grid_lmax=args.grid_lmax, reuse=reuse, nbr_out=nbr_out)
        if res['nbr'] is not None:
            res['nbr'].flush()
            print('  saved ordering + conditioning sets to %s' % args.save_nbr, flush=True)
        if reuse is not None:
            res['stats']['l_t'] = int(nbr_meta['l_t'])
            del reuse

    with stage('post-processing'):
        f = to_grid(res['x'], res, Npix, years) + P['beta_0']
        l_t = res['stats']['l_t']
        del res, nbr_out
        pf = np.empty((nY, Npix))
        for i, yr in enumerate(years):
            pf[i] = load_pf(args.pf_dir, int(yr), grid)
        eta = f + P['beta_1'] * (years[:, None] - 1990) + P['beta_2'] * pf
        p = expit(eta)

    with stage('write npz'):
        rec = {('param_' + k): P[k] for k in PARAM_FIELDS}
        np.savez(os.path.join(npz_dir, 'joint_draw_%s.npz' % tag),
                 years=years, rows=grid['rows'], cols=grid['cols'], lon=grid['lon'], lat=grid['lat'],
                 f=f, eta=eta, p=p, seed=args.seed, sample=row, draw=args.draw, m=args.m, agg=args.agg, lam=md['lam'],
                 select=args.select, cand=args.cand, cand_q=args.cand_q, cand_d=args.cand_d,
                 grid_lmax=args.grid_lmax, reuse_nbr=str(args.reuse_nbr or ''),
                 nbr_sample=int(nbr_meta['sample']) if args.reuse_nbr else row,
                 l_t=l_t, l_max=L_MAX, jitter_rel=JITTER_REL, table_h=md['cov'].tab_h,
                 codon_dir=args.codon_dir, **rec)

    if not args.no_tif:
        with stage('GeoTIFFs + PNG'):
            write_rasters(grid, years, p, tif_dir, tag, png_dir)

    print_summary()


def load_coastlines(ext):
    """Natural Earth 50m coastline polylines (lon, lat) overlapping ext; [] if unavailable."""
    if not os.path.exists(COAST_SHP):
        print('  coastline file not found (%s); skipping coastlines' % COAST_SHP, flush=True)
        return []
    import shapefile
    out = []
    for shp in shapefile.Reader(COAST_SHP).shapes():
        b = shp.bbox
        if b[2] < ext[0] or b[0] > ext[1] or b[3] < ext[2] or b[1] > ext[3]:
            continue
        pts = np.asarray(shp.points)
        for a, z in zip(shp.parts, list(shp.parts[1:]) + [len(pts)]):
            out.append((pts[a:z, 0], pts[a:z, 1]))
    return out


PANEL_SETS = {'': (1990, 2000, 2010, 2020), '_2003-2006': (2003, 2004, 2005, 2006)}


def grid_map(grid, v):
    """Masked y+x+ map of one year's raster vector v (pixels in grid['where'] order)."""
    import map_utils
    data_yp_xp = grid['data_yp_xp']
    mask_view = map_utils.grid_convert(data_yp_xp.mask, 'y-x+', 'y+x+', validate=True)
    tmp = np.zeros(data_yp_xp.shape)
    tmp[grid['where']] = v
    return np.ma.masked_array(map_utils.grid_convert(tmp, 'y-x+', 'y+x+', validate=True), mask=mask_view)


def plot_panels(grid, years, p, out_dir, tag, panel_sets=PANEL_SETS):
    """2x2 map panels of p for each set of 4 years in panel_sets
    (file joint_draw_<tag>_panel<suffix>.png)."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    xplot, yplot = grid['xplot'], grid['yplot']
    ext = np.array([xplot.min(), xplot.max(), yplot.min(), yplot.max()]) * 180.0 / np.pi
    # single-hue map, truncated so the lowest values stay distinguishable from no-data (white)
    cmap = matplotlib.colors.ListedColormap(plt.get_cmap('Blues')(np.linspace(CMAP_LO, 1.0, 256)))
    coast = load_coastlines(ext)
    years = list(years)
    for suffix, pys in panel_sets.items():
        pys = [y for y in pys if y in years]
        if not pys:
            continue
        fig, axes = plt.subplots(2, 2, figsize=(8.4, 8), layout='constrained')
        for ax, yr in zip(axes.ravel(), pys):
            im = ax.imshow(grid_map(grid, p[years.index(yr)]), vmin=0., vmax=1., cmap=cmap, extent=ext,
                           interpolation='nearest')
            for xs, ys in coast:
                ax.plot(xs, ys, color='0.25', lw=0.5)
            ax.set_xlim(ext[0], ext[1])
            ax.set_ylim(ext[2], ext[3])
            ax.set_title('joint draw %s, p, %d' % (tag, yr))
        for ax in axes.ravel()[len(pys):]:
            ax.axis('off')
        fig.colorbar(im, ax=axes, shrink=0.6)
        fig.savefig(os.path.join(out_dir, 'joint_draw_%s_panel%s.png' % (tag, suffix)), dpi=150,
                    bbox_inches='tight', pad_inches=0.05)
        plt.close(fig)


def write_rasters(grid, years, p, out_dir, tag, png_dir=None):
    import export_tif
    import map_utils

    export_tif.enable_tif_export(keep_flt=False)
    xplot, yplot = grid['xplot'], grid['yplot']
    for i, yr in enumerate(years):
        map_utils.export_raster(xplot, yplot, grid_map(grid, p[i]), 'Resistance_jointdraw_%s_%d' % (tag, yr),
                                out_dir, 'flt', view='y-x+')
    export_tif.disable_tif_export()
    plot_panels(grid, years, p, png_dir or out_dir, tag)


if __name__ == '__main__':
    main()
