"""Gap filling from whole lunar days before and after a gap, optionally on harmonic residuals.

Two related fills for interior gaps in a regular tidal record:

- :func:`lunar_day_bridge` fills each gap from the values whole lunar days (24.8412 h) earlier and
  later. With ``edge_match=True`` the two copies are offset so that they meet the record at the
  gap edges and are cross-faded across the gap (the edge-matched bridge); otherwise they are
  averaged (the ordinary lunar-day bridge). It works on any series, raw or residual.
- :func:`harmonic_residual_bridge` fits UTide to the observed values, bridges the residual with
  :func:`lunar_day_bridge`, and adds the harmonic prediction back.

The methods were used as baselines in the SCHA gap-reconstruction study (Ateljevich, in
preparation); this module is an independent implementation, not the code used there.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

__all__ = ["lunar_day_bridge", "harmonic_residual_bridge"]

#: Mean lunar day, hours.
LUNAR_DAY_H = 24.8412


def _step_hours(index: pd.Index) -> float:
    """Return the sampling step in hours of a regular DatetimeIndex.

    Raises
    ------
    ValueError
        If the index is not a DatetimeIndex or has no regular frequency.
    """
    if not isinstance(index, pd.DatetimeIndex):
        raise ValueError("lunar-day bridging needs a DatetimeIndex.")
    freq = index.freq or (pd.infer_freq(index) if index.size >= 3 else None)
    if freq is None:
        raise ValueError("lunar-day bridging needs a regular index (set or inferable freq).")
    return pd.Timedelta(pd.tseries.frequencies.to_offset(freq)) / pd.Timedelta("1h")


def _interior_runs(values: np.ndarray) -> list:
    """Return inclusive (first, last) index ranges of NaN runs with observed values on both sides."""
    miss = np.isnan(values)
    obs = np.flatnonzero(~miss)
    if obs.size == 0:
        return []
    runs = []
    i, last = obs[0], obs[-1]
    while i < last:
        if miss[i]:
            j = i
            while miss[j + 1]:
                j += 1
            runs.append((i, j))
            i = j + 1
        else:
            i += 1
    return runs


def _sample_at(r: np.ndarray, pos: np.ndarray) -> np.ndarray:
    """Interpolate linearly at fractional positions; NaN off the record or next to a missing value."""
    i0 = np.floor(pos).astype(int)
    w = pos - i0
    ok = (i0 >= 0) & (i0 + 1 < r.size)
    out = np.full(pos.size, np.nan)
    out[ok] = (1.0 - w[ok]) * r[i0[ok]] + w[ok] * r[i0[ok] + 1]
    return out


def _copies(r: np.ndarray, idx: np.ndarray, lag: float, kmax: int) -> tuple:
    """Return the nearest observed values whole lunar days before and after each position in ``idx``."""
    back = np.full(idx.size, np.nan)
    fwd = np.full(idx.size, np.nan)
    for k in range(1, kmax + 1):
        back = np.where(np.isnan(back), _sample_at(r, idx - k * lag), back)
        fwd = np.where(np.isnan(fwd), _sample_at(r, idx + k * lag), fwd)
    return back, fwd


def _bridge_array(r: np.ndarray, step_h: float, max_samples, edge_match: bool, kmax: int) -> np.ndarray:
    """Fill the interior NaN runs of one array (see :func:`lunar_day_bridge`)."""
    out = r.copy()
    lag = LUNAR_DAY_H / step_h

    def edge_residual(i, side):
        if not (0 <= i < r.size) or not np.isfinite(r[i]):
            return 0.0
        return float(np.nan_to_num(r[i] - _copies(r, np.array([i]), lag, kmax)[side][0]))

    for i0, i1 in _interior_runs(r):
        if max_samples is not None and i1 - i0 + 1 > max_samples:
            continue
        idx = np.arange(i0, i1 + 1)
        back, fwd = _copies(r, idx, lag, kmax)
        if edge_match:
            w = np.arange(1, idx.size + 1) / (idx.size + 1.0)
            a = back + edge_residual(i0 - 1, 0)
            b = fwd + edge_residual(i1 + 1, 1)
            out[idx] = np.where(np.isnan(a), b, np.where(np.isnan(b), a, (1.0 - w) * a + w * b))
        else:
            with np.errstate(invalid="ignore"):
                both = np.vstack([back, fwd])
                n = np.sum(np.isfinite(both), axis=0)
                out[idx] = np.where(n > 0, np.nansum(both, axis=0) / np.maximum(n, 1), np.nan)
    return out


def _apply(ts, func):
    """Apply an array function to a Series or to each column of a DataFrame."""
    if isinstance(ts, pd.Series):
        return pd.Series(func(ts.to_numpy(dtype=float)), index=ts.index, name=ts.name)
    if isinstance(ts, pd.DataFrame):
        return ts.apply(lambda c: pd.Series(func(c.to_numpy(dtype=float)), index=ts.index))
    raise TypeError("ts must be a pandas Series or DataFrame.")


def lunar_day_bridge(ts, max_gap=None, edge_match: bool = True, max_lunar_days: int = 6):
    """Fill interior gaps from the values whole lunar days before and after.

    For each missing sample, the backward copy is the value ``k`` lunar days earlier for the
    smallest ``k`` (1 to ``max_lunar_days``) whose value is observed, and likewise forward.
    Fractional sample positions are interpolated linearly, only between two observed samples.

    With ``edge_match=True``, let ``t0`` and ``t1`` be the last observed sample before the gap
    and the first after it, ``n`` the number of missing samples and ``w_i = i / (n + 1)``. The
    edge residuals are ``r0 = y(t0) - F(t0)`` and ``r1 = y(t1) - B(t1)``, with ``F`` and ``B`` the
    backward and forward copies, and the fill is ``(1 - w) (F + r0) + w (B + r1)``. The fill so
    meets the record at both edges. If one side has no copy, the other side's offset copy is
    used; an edge residual that cannot be formed is taken as zero. With ``edge_match=False`` the
    fill is the mean of the available copies.

    Parameters
    ----------
    ts : pandas.Series or pandas.DataFrame
        Regular time series (DatetimeIndex with a set or inferable frequency); NaN marks gaps.
        A DataFrame is filled column by column.
    max_gap : str or pandas.Timedelta, optional
        Longest gap to fill; longer gaps are left as NaN. Default: no limit.
    edge_match : bool, optional
        Offset and cross-fade the copies to meet the record at the gap edges (default True).
    max_lunar_days : int, optional
        Largest number of lunar days searched on each side (default 6).

    Returns
    -------
    pandas.Series or pandas.DataFrame
        Same shape and index as ``ts``. Gaps touching the start or end of the record are not
        filled (the bridge needs both edges), nor are samples with no copy on either side.

    Raises
    ------
    ValueError
        If the index is not a regular DatetimeIndex or ``max_lunar_days`` is less than 1.
    TypeError
        If ``ts`` is not a Series or DataFrame.
    """
    if max_lunar_days < 1:
        raise ValueError("max_lunar_days must be at least 1.")
    if not isinstance(ts, (pd.Series, pd.DataFrame)):
        raise TypeError("ts must be a pandas Series or DataFrame.")
    step_h = _step_hours(ts.index)
    max_samples = None
    if max_gap is not None:
        max_samples = int(np.floor(pd.Timedelta(max_gap) / pd.Timedelta(hours=step_h) + 1e-9))
    return _apply(ts, lambda r: _bridge_array(r, step_h, max_samples, edge_match, int(max_lunar_days)))


def harmonic_residual_bridge(ts, lat: float, max_gap=None, edge_match: bool = True,
                             max_lunar_days: int = 6, **solve_kw):
    """Fill interior gaps by a UTide harmonic fit plus a lunar-day bridge of its residual.

    UTide is fitted to the observed values of each series and its prediction ``h`` is evaluated
    at every time. The residual ``y - h`` is bridged with :func:`lunar_day_bridge`, and the fill
    is ``h`` plus the bridged residual. Observed values are returned unchanged. With the defaults
    this is the edge-matched residual bridge.

    Parameters
    ----------
    ts : pandas.Series or pandas.DataFrame
        Regular time series (DatetimeIndex); NaN marks gaps. A DataFrame is filled column by
        column, with a separate harmonic fit for each column.
    lat : float
        Latitude in degrees north, for UTide's nodal corrections.
    max_gap : str or pandas.Timedelta, optional
        Longest gap to fill; see :func:`lunar_day_bridge`.
    edge_match : bool, optional
        Passed to :func:`lunar_day_bridge` (default True).
    max_lunar_days : int, optional
        Passed to :func:`lunar_day_bridge` (default 6).
    **solve_kw
        Options for ``utide.solve``, overriding the defaults ``method="ols"``,
        ``conf_int="none"``, ``trend=True`` and ``verbose=False``.

    Returns
    -------
    pandas.Series or pandas.DataFrame
        Same shape and index as ``ts``, with interior gaps filled as in :func:`lunar_day_bridge`.

    Raises
    ------
    ValueError
        If the index is not a regular DatetimeIndex, or a series has no observed values.
    TypeError
        If ``ts`` is not a Series or DataFrame.
    """
    import utide

    if not isinstance(ts, (pd.Series, pd.DataFrame)):
        raise TypeError("ts must be a pandas Series or DataFrame.")
    step_h = _step_hours(ts.index)
    t = ts.index.values
    opts = dict(method="ols", conf_int="none", trend=True, verbose=False)
    opts.update(solve_kw)
    max_samples = None
    if max_gap is not None:
        max_samples = int(np.floor(pd.Timedelta(max_gap) / pd.Timedelta(hours=step_h) + 1e-9))

    def fill(y):
        ok = np.isfinite(y)
        if not ok.any():
            raise ValueError("harmonic_residual_bridge: a series has no observed values.")
        coef = utide.solve(t[ok], y[ok], lat=lat, **opts)
        h = np.asarray(utide.reconstruct(t, coef, verbose=False).h)
        bridged = _bridge_array(y - h, step_h, max_samples, edge_match, int(max_lunar_days))
        return np.where(ok, y, h + bridged)

    return _apply(ts, fill)
