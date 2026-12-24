#!/usr/bin/env python
# -*- coding: utf-8 -*-

import os
import numpy as np
import pandas as pd
import pytest

from numpy.testing import (
    assert_array_almost_equal,
    assert_array_equal,
    assert_almost_equal,
)
from numpy import pi
from vtools.data.timeseries import rts
from vtools.data.vtime import minutes, hours, days
from vtools.data.sample_series import *
from vtools.functions.filter import (
    butterworth,
    godin,
    cosine_lanczos,
    ts_gaussian_filter,
    lowpass_cosine_lanczos_filter_coef,
    pl33,
    pl66,
)

# Fixture for common filtering parameters.
@pytest.fixture
def filter_params():
    return {
        "num_ts": 1000,
        "two_to_ten": 2**10,
    }

def test_butterworth(filter_params):
    """Test Butterworth filter on a 1-hour interval series with four frequencies."""
    st = pd.Timestamp(1990, 2, 3, 11, 15)
    num = filter_params["two_to_ten"]
    delta = hours(1)
    f1, f2, f3, f4 = 0.76, 0.44, 0.95, 1.23
    pi = np.pi
    av1 = f1 * pi / 12.0
    av2 = f2 * pi / 12.0
    av3 = f3 * pi / 12.0
    av4 = f4 * pi / 12.0
    data = [np.sin(av1 * k) + 0.7 * np.cos(av2 * k) +
            2.4 * np.sin(av3 * k) + 0.1 * np.sin(av4 * k)
            for k in np.arange(num)]
    ts0 = rts(data, st, delta)
    ts_filt = butterworth(ts0, cutoff_period=hours(40))
    assert ts_filt.index.freq == ts0.index.freq

def test_butterworth_noevenorder():
    """Test that a Butterworth filter with non-even order raises a ValueError."""
    start = pd.Timestamp(2000, 2, 3)
    freq = hours(1)
    data = np.arange(100)
    ts0 = rts(data, start, freq)
    with pytest.raises(ValueError):
        butterworth(ts0, order=7)

def _make_hourly_ts(n=200):
    start = pd.Timestamp(2000, 2, 3)
    freq = hours(1)
    data = np.sin(np.linspace(0, 10 * np.pi, n))
    return rts(data, start, freq)


def test_butterworth_both_period_and_frequency_raises():
    ts0 = _make_hourly_ts()
    with pytest.raises(ValueError, match="simultaneously"):
        butterworth(ts0, cutoff_period=hours(40), cutoff_frequency=0.2)


def test_butterworth_missing_cutoff_raises():
    ts0 = _make_hourly_ts()
    with pytest.raises(ValueError, match="must be given"):
        butterworth(ts0)


def test_butterworth_cutoff_frequency_branch_preserves_freq():
    ts0 = _make_hourly_ts()
    ts_filt = butterworth(ts0, cutoff_frequency=0.2)
    assert ts_filt.index.freq == ts0.index.freq
    assert ts_filt.shape == ts0.shape


def test_butterworth_cutoff_period_string_branch_preserves_freq():
    ts0 = _make_hourly_ts()
    # use lowercase 'h' to avoid Pandas4Warning for 'H'
    ts_filt = butterworth(ts0, cutoff_period="40h")
    assert ts_filt.index.freq == ts0.index.freq
    assert ts_filt.shape == ts0.shape


def test_butterworth_cutoff_period_calendar_rejected():
    ts0 = _make_hourly_ts()
    # Calendar-dependent periods (month/year) should not be allowed for fixed-interval math
    with pytest.raises(TypeError):
        butterworth(ts0, cutoff_period="1ME")




def test_godin(filter_params):
    """Test Godin filter on a 1-hour interval series with four frequencies."""
    st = pd.Timestamp(1990, 2, 3, 11, 15)
    num = filter_params["two_to_ten"]
    delta = hours(1)
    f1, f2, f3, f4 = 0.76, 0.44, 0.95, 1.23
    av1 = f1 * np.pi / 12
    av2 = f2 * np.pi / 12
    av3 = f3 * np.pi / 12
    av4 = f4 * np.pi / 12
    data = [np.sin(av1 * k) + 0.7 * np.cos(av2 * k) +
            2.4 * np.sin(av3 * k) + 0.1 * np.sin(av4 * k)
            for k in range(num)]
    ts0 = rts(data, st, delta)
    ts_filt = godin(ts0)
    assert ts_filt.index.freq == ts0.index.freq

def test_godin_15min():
    """Test Godin filtering on a 15-minute series with a NaN."""
    data = [1.0] * 800 + [2.0] * 400 + [1.0] * 400
    data = np.array(data)
    data[336] = np.nan
    st = pd.Timestamp(1990, 2, 3, 11, 15)
    delta = minutes(15)
    ts = rts(data, st, delta)
    nt3 = godin(ts)
    npout = nt3.to_numpy().ravel()
    assert np.all(np.isnan(npout[0:144]))
    assert_array_almost_equal(npout[144:192], [1] * 48, decimal=12)
    assert np.all(np.isnan(npout[192:481]))
    assert_array_almost_equal(npout[481:656], [1.] * 175, decimal=12)
    assert np.all(np.greater(nt3.to_numpy()[656:944], 1))
    assert np.isclose(npout[868], 1.916618441)
    assert_array_almost_equal(npout[944:1056], [2.] * 112, decimal=12)
    assert np.all(np.greater(npout[1056:1344], 1))
    assert np.isclose(npout[1284], 1.041451845)
    assert_array_almost_equal(npout[1344:1456], [1.] * 112, decimal=12)
    assert np.all(np.isnan(npout[1456:1600]))

def test_godin_series_blanks_ends_like_dataframe():
    """A Series input gets NaN within one half-width of the ends, as a DataFrame does."""
    idx = pd.date_range("1990-02-03", periods=1600, freq="15min")
    data = np.ones(1600)
    data[700] = np.nan
    out_s = godin(pd.Series(data, index=idx)).to_numpy().ravel()
    out_df = godin(pd.DataFrame({"x": data}, index=idx)).to_numpy().ravel()
    np.testing.assert_array_equal(np.isnan(out_s), np.isnan(out_df))
    assert np.all(np.isnan(out_s[:144])) and np.all(np.isnan(out_s[-144:]))
    assert_array_almost_equal(out_s[144:556], 1.0, decimal=12)
    assert np.all(np.isnan(out_s[556:845]))


def test_godin_2d():
    """Test Godin filter on a 2-dimensional dataset."""
    st = pd.Timestamp(1990, 2, 3, 11, 15)
    ndx = pd.date_range(start=st, freq='15min', periods=1600)
    d1 = [1.0] * 800 + [2.0] * 400 + [1.0] * 400
    d2 = [1.0] * 800 + [2.0] * 400 + [1.0] * 400
    df = pd.DataFrame({"x": d1, "y": d2}, index=ndx)
    df.iloc[336, :] = np.nan
    nt3 = godin(df)
    arr = nt3.to_numpy()
    d1_out = arr[:, 0]
    d2_out = arr[:, 1]
    assert_array_almost_equal(d1_out[144:192], [1] * 48, decimal=12)
    assert np.all(np.isnan(d1_out[192:481]))
    assert_array_almost_equal(d1_out[481:656], [1] * 175, decimal=12)
    assert np.all(np.greater(d1_out[656:944], 1))
    assert np.isclose(d1_out[868], 1.916618441)
    assert_array_almost_equal(d1_out[944:1056], [2] * 112, decimal=12)
    assert np.all(np.greater(d1_out[1056:1344], 1))
    assert np.isclose(d1_out[1284], 1.041451845)
    assert_array_almost_equal(d1_out[1344:1456], [1] * 112, decimal=12)
    assert np.all(np.isnan(d1_out[1456:1600]))
    assert_array_almost_equal(d2_out[144:192], [1] * 48, decimal=12)
    assert np.all(np.isnan(d2_out[192:481]))
    assert_array_almost_equal(d2_out[481:656], [1] * 175, decimal=12)
    assert np.all(np.greater(d2_out[656:944], 1))
    assert np.isclose(d2_out[868], 1.916618441)
    assert_array_almost_equal(d2_out[944:1056], [2] * 112, decimal=12)
    assert np.all(np.greater(d2_out[1056:1344], 1))
    assert np.isclose(d2_out[1284], 1.041451845)
    assert_array_almost_equal(d2_out[1344:1456], [1] * 112, decimal=12)
    assert np.all(np.isnan(d2_out[1456:1600]))

def test_godin_csv():
    """
    Test Godin filter against expected results from CSV files.
    The CSV files 'godintest1.csv' and 'godintest-vtools.csv' contain the input
    and expected output (from vtools) respectively.
    """
    fname_input = os.path.join(os.path.dirname(__file__), 'test_data/godintest1.csv')
    ts = pd.read_csv(fname_input, parse_dates=True, index_col=0)
    ts.index.freq = ts.index.inferred_freq
    tsg = godin(ts)
    fname_expected = os.path.join(os.path.dirname(__file__), 'test_data/godintest-vtools.csv')
    tsg_vtools = pd.read_csv(fname_expected, parse_dates=True, index_col=0)
    tsg_vtools.index.freq = tsg_vtools.index.inferred_freq
    assert_array_almost_equal(
        tsg_vtools.loc['05JAN1990':'15FEB1990'].values,
        tsg.loc['05JAN1990':'15FEB1990'].values
    )

def test_lanczos_cos_filter_coef():
    """Test the sum of cosine Lanczos filter coefficients."""
    cf = 0.2
    m = 10
    coef = lowpass_cosine_lanczos_filter_coef(cf, m, False)
    coef = np.array(coef)
    coefsum = np.sum(coef)
    assert_almost_equal(np.abs(1.0 - coefsum), 0.0, decimal=1)
    m = 40
    coef = lowpass_cosine_lanczos_filter_coef(cf, m, False)
    coef = np.array(coef)
    coefsum = np.sum(coef)
    assert_almost_equal(np.abs(1.0 - coefsum), 0.0, decimal=3)

def test_lanczos_cos_filter_phase_neutral():
    """Test the phase neutrality of the cosine Lanczos filter."""
    t = np.linspace(0, 2000, 2001)
    xlow = np.cos(2 * np.pi * t / (4. * 24))
    xhigh = np.cos(2 * np.pi * t / 6.)
    st = pd.Timestamp(1990, 2, 3, 11, 15)
    delta = hours(1)
    ts = rts(xlow + xhigh, st, delta)
    nt1 = cosine_lanczos(ts, cutoff_period=hours(30), filter_len=200)
    nt1 = nt1.rename(columns={nt1.columns[0]: "nt1"})
    nt1["nt2"] = xlow
    absdiff = (nt1["nt1"] - nt1["nt2"]).abs().max()
    assert_almost_equal(absdiff, 0, decimal=1)

def test_lanczos_cos_filter_period_freq_api():
    """Test the cutoff period and frequency API of the cosine Lanczos filter."""
    t = np.linspace(0, 1.0, 2001)
    xlow = np.sin(2 * np.pi * 5 * t)
    xhigh = np.sin(2 * np.pi * 250 * t)
    st = pd.Timestamp(1990, 2, 3, 11, 15)
    delta = hours(1)
    ts = rts(xlow + xhigh, st, delta)
    nt1 = cosine_lanczos(ts, cutoff_period=hours(30), filter_len=20, padtype="even")
    cutoff_frequency = 2.0 / 30
    nt2 = cosine_lanczos(ts, cutoff_frequency=cutoff_frequency, filter_len=20, padtype="even")
    assert np.abs(nt1.to_numpy() - nt2.to_numpy()).max() == 0

def test_lanczos_cos_filter_len_api():
    """Test the filter length API of the cosine Lanczos filter."""
    t = np.linspace(0, 1.0, 2001)
    xlow = np.sin(2 * np.pi * 5 * t)
    xhigh = np.sin(2 * np.pi * 250 * t)
    st = pd.Timestamp(1990, 2, 3, 11, 15)
    delta = hours(1)
    ts = rts(xlow + xhigh, st, delta)
    nt1 = cosine_lanczos(ts, cutoff_period=hours(40), padtype="even")
    assert nt1.index.freq == ts.index.freq
    nt2 = cosine_lanczos(ts, cutoff_period=hours(40), filter_len=50, padtype="even")
    assert np.abs(nt1.to_numpy() - nt2.to_numpy()).max() == 0

def test_lanczos_cos_filter_len():
    """Test the cosine Lanczos filter length parameter."""
    data = [
        2.0 * np.cos(2 * pi * i / 5 + 0.8) +
        3.0 * np.cos(2 * pi * i / 45 + 0.1) +
        7.0 * np.cos(2 * pi * i / 55 + 0.3)
        for i in range(1000)
    ]
    data = np.array(data)
    st = pd.Timestamp(1990, 2, 3, 11, 15)
    delta = hours(1)
    ts = rts(data, st, delta)
    t1 = cosine_lanczos(ts, cutoff_period=hours(30), filter_len=24)
    t2 = cosine_lanczos(ts, cutoff_period=hours(30), filter_len=days(1))
    assert_array_equal(t1.to_numpy(), t2.to_numpy())
    with pytest.raises(TypeError):
        cosine_lanczos(ts, cutoff_period=hours(30), filter_len="invalid")

def test_lanczos_cos_filter_nan():
    """Test that the cosine Lanczos filter handles NaN values correctly."""
    data = [
        2.0 * np.cos(2 * pi * i / 5 + 0.8) +
        3.0 * np.cos(2 * pi * i / 45 + 0.1) +
        7.0 * np.cos(2 * pi * i / 55 + 0.3)
        for i in range(1000)
    ]
    data = np.array(data)
    nanloc = 336
    data[nanloc] = np.nan
    st = pd.Timestamp(1990, 2, 3, 11, 15)
    delta = hours(1)
    ts = rts(data, st, delta)
    m = 20
    nt1 = cosine_lanczos(ts, cutoff_period=hours(30), filter_len=m, padtype="even")
    nanidx = np.where(np.isnan(nt1.to_numpy()))[0]
    nanidx_should_be = np.arange(nanloc - 2 * m, nanloc + 2 * m + 1)
    assert_array_equal(nanidx, nanidx_should_be)

def test_gaussian_filter():
    """Test the Gaussian filter on data with a NaN for various orders."""
    data = [
        2.0 * np.cos(2 * pi * i / 5 + 0.8) +
        3.0 * np.cos(2 * pi * i / 45 + 0.1) +
        7.0 * np.cos(2 * pi * i / 55 + 0.3)
        for i in range(1000)
    ]
    data = np.array(data)
    nanloc = 336
    data[nanloc] = np.nan
    st = pd.Timestamp(1990, 2, 3, 11, 15)
    delta = hours(1)
    ts = rts(data, st, delta)
    sigma = 2
    for order in range(4):
        filtered = ts_gaussian_filter(ts, sigma, order=order)
        assert filtered is not None


def _pl_amplitude(filt, interval, periods_h, **kwargs):
    """Return the filter amplitude response at periods_h from a unit impulse."""
    n = 1201 if interval == "1h" else 4801
    impulse = np.zeros(n)
    impulse[n // 2] = 1.0
    ts = pd.Series(impulse, index=pd.date_range("2000-01-01", periods=n, freq=interval))
    w = filt(ts, **kwargs).fillna(0.0).to_numpy()
    dt_h = pd.Timedelta(interval) / pd.Timedelta("1h")
    k = np.arange(n) - n // 2
    return np.array([np.sum(w * np.cos(2 * np.pi * dt_h / p * k)) for p in periods_h])


@pytest.mark.parametrize(
    "filt,nweights,amp_24_39,amp_12_5,passband_tol",
    # Table 3 of WHOI TR 85-35 (PL64 is the 129-weight relative of PL66)
    # PL33's short truncation overshoots ~7% at 70-100h (WHOI TR 85-35, Fig. 7)
    [(pl33, 67, 0.05299, 0.00544, 0.08), (pl66, 135, 0.03582, 0.00002, 0.01)],
)
def test_pl_frequency_response(filt, nweights, amp_24_39, amp_12_5, passband_tol):
    """PL33/PL66 hourly response reproduces the published characteristics."""
    from scipy.optimize import brentq

    impulse_resp = _pl_amplitude(filt, "1h", [24.39, 12.5])
    assert_array_almost_equal(np.abs(impulse_resp), [amp_24_39, amp_12_5], decimal=3)

    resp = lambda p: _pl_amplitude(filt, "1h", [p])[0]
    assert abs(brentq(lambda p: resp(p) - 0.5, 25, 45) - 33.0) < 0.5  # half amplitude
    assert abs(brentq(lambda p: resp(p) ** 2 - 0.5, 25, 60) - 38.0) < 0.5  # half power
    # Pass band is T > 2*33.3h, stop band T < 2*33.3h/3
    assert np.all(np.abs(_pl_amplitude(filt, "1h", [70, 100, 300, 1e5]) - 1) < passband_tol)
    assert np.all(np.abs(_pl_amplitude(filt, "1h", [6, 12.42, 21.5, 23.93])) < 0.06)

    n = 1201
    impulse = np.zeros(n)
    impulse[n // 2] = 1.0
    ts = pd.Series(impulse, index=pd.date_range("2000-01-01", periods=n, freq="1h"))
    assert np.count_nonzero(filt(ts).fillna(0.0)) == nweights


@pytest.mark.parametrize("filt", [pl33, pl66])
def test_pl_frequency_response_independent_of_dt(filt):
    """A 15min series has the same response in hours as an hourly series."""
    periods = [12.42, 23.93, 25.82, 33.33, 38.0, 48.0, 100.0]
    assert_array_almost_equal(
        _pl_amplitude(filt, "15min", periods), _pl_amplitude(filt, "1h", periods), decimal=2
    )


def test_pl_edges_and_columns():
    """PL filters NaN the edges, pass constants and filter DataFrame columns."""
    n = 500
    idx = pd.date_range("2000-01-01", periods=n, freq="1h")
    df = pd.DataFrame({"a": np.ones(n), "b": 2.0 * np.ones(n)}, index=idx)
    out = pl66(df)
    assert isinstance(out, pd.DataFrame)
    assert out.iloc[:67].isna().all().all() and out.iloc[-67:].isna().all().all()
    assert_array_almost_equal(out.iloc[67:-67].to_numpy(), df.iloc[67:-67].to_numpy())
    with pytest.raises(ValueError):
        pl33(df.iloc[:60])
    with pytest.raises(ValueError):
        pl33(df, cutoff_period="3h")


if __name__ == "__main__":
    pytest.main([__file__])
