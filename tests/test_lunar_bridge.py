import numpy as np
import pandas as pd
import pytest

from vtools.functions.lunar_bridge import LUNAR_DAY_H, harmonic_residual_bridge, lunar_day_bridge


def _record(days=20, step="15min", level=None):
    idx = pd.date_range("2024-01-01", periods=int(days * 24 * 4) + 1, freq=step)
    th = (idx - idx[0]) / pd.Timedelta("1h")
    y = np.cos(2 * np.pi * th / (LUNAR_DAY_H / 2)) + 0.4 * np.cos(2 * np.pi * th / LUNAR_DAY_H + 0.7)
    if level is not None:
        y = y + level(th)
    return pd.Series(y, index=idx, name="stage")


def _gap(ts, start, hours):
    g = ts.copy()
    t0 = pd.Timestamp(start)
    mask = (g.index >= t0) & (g.index < t0 + pd.Timedelta(hours=hours))
    g[mask] = np.nan
    return g, mask


@pytest.mark.parametrize("edge_match", [True, False])
def test_lunar_periodic_signal_with_linear_trend_is_recovered(edge_match):
    # gap shorter than a lunar day, so both copies are one lunar day away
    truth = _record(level=lambda th: 0.002 * th)
    gapped, mask = _gap(truth, "2024-01-10 03:00", 20)
    filled = lunar_day_bridge(gapped, edge_match=edge_match)
    # only error left is linear interpolation at fractional lunar-day lags (15 min sampling)
    assert np.max(np.abs(filled[mask] - truth[mask])) < 0.01
    pd.testing.assert_series_equal(filled[~mask], truth[~mask])


def test_edge_match_meets_record_at_gap_edges_and_plain_bridge_does_not():
    # level step two days before the gap: the backward copy sits on the old level
    truth = _record(level=lambda th: np.where(th > 200, 1.0, 0.0))
    gapped, mask = _gap(truth, "2024-01-10 03:00", 24)
    first, last = np.flatnonzero(mask)[[0, -1]]
    em = lunar_day_bridge(gapped, edge_match=True).to_numpy()
    plain = lunar_day_bridge(gapped, edge_match=False).to_numpy()
    y = truth.to_numpy()
    assert abs(em[first] - y[first]) < 0.05 and abs(em[last] - y[last]) < 0.05
    assert abs(plain[first] - y[first]) > 0.3


def test_record_end_gaps_and_gaps_longer_than_max_gap_stay_missing():
    truth = _record()
    gapped = truth.copy()
    gapped.iloc[:20] = np.nan
    gapped.iloc[-20:] = np.nan
    gapped, long_mask = _gap(gapped, "2024-01-08 00:00", 48)
    gapped, short_mask = _gap(gapped, "2024-01-14 00:00", 6)
    filled = lunar_day_bridge(gapped, max_gap="12h")
    assert filled.iloc[:20].isna().all() and filled.iloc[-20:].isna().all()
    assert filled[long_mask].isna().all()
    assert filled[short_mask].notna().all()


def test_no_copy_within_search_range_leaves_nan():
    truth = _record(days=6)
    gapped = truth.copy()
    gapped.iloc[96 * 2:96 * 4] = np.nan  # two days missing, one lunar day each side is also missing
    gapped.iloc[96 * 1:96 * 2 - 10] = np.nan
    gapped.iloc[96 * 4 + 10:96 * 5] = np.nan
    filled = lunar_day_bridge(gapped, max_lunar_days=1)
    assert filled.isna().any()


def test_dataframe_columns_filled_independently():
    a = _record()
    b = 2 * _record(level=lambda th: 0.001 * th)
    df = pd.concat([a.rename("a"), b.rename("b")], axis=1)
    gapped = df.copy()
    gapped.loc["2024-01-10 03:00":"2024-01-10 20:00", "a"] = np.nan
    out = lunar_day_bridge(gapped)
    pd.testing.assert_series_equal(out["b"], gapped["b"])
    assert out["a"].notna().all()


def test_irregular_index_and_bad_arguments_raise():
    idx = pd.DatetimeIndex(["2024-01-01 00:00", "2024-01-01 00:15", "2024-01-01 00:40", "2024-01-01 01:00"])
    with pytest.raises(ValueError, match="regular index"):
        lunar_day_bridge(pd.Series([1.0, np.nan, 2.0, 3.0], index=idx))
    with pytest.raises(ValueError, match="max_lunar_days"):
        lunar_day_bridge(_record(days=3), max_lunar_days=0)
    with pytest.raises(TypeError):
        lunar_day_bridge(np.arange(5.0))


def test_harmonic_residual_bridge_recovers_tide_and_keeps_observed_values():
    idx = pd.date_range("2024-01-01", "2024-03-01", freq="15min")
    th = (idx - idx[0]) / pd.Timedelta("1h")
    m2, k1 = 2 * np.pi / 12.4206012, 2 * np.pi / 23.9344696
    truth = pd.Series(1.0 * np.cos(m2 * th) + 0.4 * np.cos(k1 * th + 1.0) + 0.002 * th, index=idx)
    gapped, mask = _gap(truth, "2024-02-01 00:00", 36)
    filled = harmonic_residual_bridge(gapped, lat=38.0)
    assert np.max(np.abs(filled[mask] - truth[mask])) < 0.02
    pd.testing.assert_series_equal(filled[~mask], truth[~mask])
