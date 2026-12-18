"""Vectorised reimplementation of `st_cov_fun.my_st` (inc=0, ecc=0, sf=0).

my_st(x, y, amp=sigma, scale, inc=0, ecc=0, st=time_scale, sd=0.5, tlc, sf=0)
with x, y columns (lon, lat, year), lon/lat in radians:

    d   = great-circle angle between (lon, lat) pairs / scale
    k   = tlc/sd ;  c = 1/sd - k ;  ov = 1/(k + c)
    g   = 1 / (c*exp(-|dt|/time_scale) + k)
    C   = sigma^2 * ov / g                                   if d == 0
    C   = sigma^2 * ov / g * exp(-d^2)                       elif g > 5
    C   = sigma^2 * ov * 2^(1-g)/Gamma(g+1) * x^g * K_g(x),  x = 2*sqrt(g)*d

At dt = 0, g = sd = 0.5 and C = sigma^2 * exp(-sqrt(2)*d).

Three evaluation paths:
  * `STCov.cov` / `STCov.corr`: exact (scipy.special.kv), numpy, grouped by dt.
  * `STCov.table`: per-integer-dt correlation tables on a fine grid in d/scale,
    used by the numba kernels (`cov_nb`) for the millions of evaluations in
    the Vecchia construction. dt = 0 is always evaluated in closed form.
"""
import numpy as np
from scipy.special import kv, gamma as gamma_fn
import numba

SD = 0.5    # fixed in model.py
SQRT2 = np.sqrt(2.0)


# ----------------------------------------------------------------------------
# Geometry
# ----------------------------------------------------------------------------
def unit_vectors(lon, lat):
    """(lon, lat) in radians -> (n, 3) unit vectors."""
    lon = np.asarray(lon, dtype=float)
    lat = np.asarray(lat, dtype=float)
    cl = np.cos(lat)
    return np.stack([cl * np.cos(lon), cl * np.sin(lon), np.sin(lat)], axis=-1)


def great_circle(lon1, lat1, lon2, lat2):
    """Great-circle angle (radians), haversine form, broadcasting."""
    dlon = 0.5 * (lon2 - lon1)
    dlat = 0.5 * (lat2 - lat1)
    a = np.sin(dlat) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon) ** 2
    return 2.0 * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


def chord_to_angle(chord):
    return 2.0 * np.arcsin(np.clip(0.5 * chord, 0.0, 1.0))


# ----------------------------------------------------------------------------
# Covariance
# ----------------------------------------------------------------------------
class STCov:
    def __init__(self, sigma, scale, time_scale, tlc, sd=SD):
        self.sigma = float(sigma)
        self.sigma2 = self.sigma ** 2
        self.scale = float(scale)
        self.time_scale = float(time_scale)
        self.tlc = float(tlc)
        self.sd = float(sd)
        self.k = self.tlc / self.sd
        self.c = 1.0 / self.sd - self.k
        self.ov = 1.0 / (self.k + self.c)
        self.tab = None
        self.tab_h = None

    # --- temporal part ------------------------------------------------------
    def g(self, dt):
        return 1.0 / (self.c * np.exp(-np.abs(dt) / self.time_scale) + self.k)

    def lam(self):
        """Spatial angle with the same correlation as a 1-year lag at d = 0:
        exp(-sqrt(2) * lam / scale) = ov / g(1)."""
        return -self.scale / SQRT2 * np.log(self.ov / self.g(1.0))

    # --- exact evaluation ---------------------------------------------------
    def _corr_fixed_g(self, r, g):
        """Correlation (C / sigma^2) for scaled distance r at fixed g."""
        r = np.asarray(r, dtype=float)
        out = np.empty_like(r)
        zero = r == 0
        out[zero] = self.ov / g
        nz = ~zero
        if g > 5:
            out[nz] = self.ov / g * np.exp(-r[nz] ** 2)
        elif g == 0.5:
            out[nz] = self.ov / g * np.exp(-SQRT2 * r[nz])
        else:
            x = 2.0 * np.sqrt(g) * r[nz]
            with np.errstate(over='ignore', invalid='ignore', under='ignore'):
                v = self.ov * 2.0 ** (1.0 - g) / gamma_fn(g + 1.0) * x ** g * kv(g, x)
            v[~np.isfinite(v)] = 0.0   # kv underflow at huge x
            out[nz] = v
        return out

    def corr(self, d, dt):
        """Exact C / sigma^2 for great-circle angle d (radians) and lag dt."""
        d, dt = np.broadcast_arrays(np.asarray(d, float), np.abs(np.asarray(dt, float)))
        r = d / self.scale
        out = np.empty(d.shape)
        udt, inv = np.unique(dt.ravel(), return_inverse=True)
        inv = inv.reshape(d.shape)
        for i, t in enumerate(udt):
            m = inv == i
            out[m] = self._corr_fixed_g(r[m], self.g(t) if t != 0 else self.sd)
        return out

    def cov(self, d, dt):
        return self.sigma2 * self.corr(d, dt)

    def cov_points(self, X, Y):
        """Exact covariance matrix between rows of X and Y, columns (lon, lat, t)."""
        X = np.atleast_2d(X)
        Y = np.atleast_2d(Y)
        d = great_circle(X[:, None, 0], X[:, None, 1], Y[None, :, 0], Y[None, :, 1])
        dt = X[:, None, 2] - Y[None, :, 2]
        return self.cov(d, dt)

    # --- tabulation for the numba kernels -----------------------------------
    def build_table(self, dt_max, h=2e-5):
        """tab[dt, i] = C/sigma^2 at r = i*h (r = d/scale), dt = 0..dt_max,
        r from 0 to pi/scale (+2 cells). Row 0 (dt = 0) is filled but the
        kernels use the closed form there."""
        n = int(np.ceil(np.pi / self.scale / h)) + 3
        r = np.arange(n) * h
        tab = np.empty((dt_max + 1, n))
        for t in range(dt_max + 1):
            tab[t] = self._corr_fixed_g(r, self.g(t) if t != 0 else self.sd)
        self.tab = tab
        self.tab_h = h
        return tab

    def nb_args(self):
        """Arguments for `cov_nb`: (sigma2, scale, tab, h)."""
        assert self.tab is not None, 'call build_table first'
        return self.sigma2, self.scale, self.tab, self.tab_h


# ----------------------------------------------------------------------------
# numba kernels (table lookup; dt must be integer valued)
# ----------------------------------------------------------------------------
@numba.njit(cache=True, fastmath=False)
def cov_nb(ux, uy, uz, t1, vx, vy, vz, t2, sigma2, scale, tab, h):
    dx = ux - vx
    dy = uy - vy
    dz = uz - vz
    chord = np.sqrt(dx * dx + dy * dy + dz * dz)
    hc = 0.5 * chord
    if hc > 1.0:
        hc = 1.0
    r = 2.0 * np.arcsin(hc) / scale
    idt = int(abs(t1 - t2) + 0.5)
    if idt == 0:
        return sigma2 * np.exp(-1.4142135623730951 * r)
    u = r / h
    i = int(u)
    w = u - i
    row = tab[idt]
    return sigma2 * ((1.0 - w) * row[i] + w * row[i + 1])


@numba.njit(cache=True, parallel=True)
def cross_cov_dot(U, t, V, tv, alpha, sigma2, scale, tab, h):
    """out[i] = sum_j C((U[i], t[i]), (V[j], tv[j])) * alpha[j]."""
    n = U.shape[0]
    m = V.shape[0]
    out = np.empty(n)
    for i in numba.prange(n):
        s = 0.0
        for j in range(m):
            s += cov_nb(U[i, 0], U[i, 1], U[i, 2], t[i],
                        V[j, 0], V[j, 1], V[j, 2], tv[j],
                        sigma2, scale, tab, h) * alpha[j]
        out[i] = s
    return out
