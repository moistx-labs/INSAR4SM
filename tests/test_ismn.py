"""Offline tests of the ISMN reader (synthetic values, no ISMN data)."""
import numpy as np
from insar4sm.ismn import read_ismn


def test_stm_keeps_only_good_values(tmp_path):
    f = tmp_path / 'station.stm'
    f.write_text('NET NET Station 33.0 -115.0 100.0 0.05 0.05 Sensor\n'
                 '2026/01/01 01:00 0.2000 G M\n2026/01/01 00:00 0.1000 G M\n2026/01/01 02:00 0.9000 C03 M\n')
    sm = read_ismn(str(f))
    assert np.allclose(sm.values, [0.1, 0.2])
    assert sm.index.is_monotonic_increasing


def test_csv(tmp_path):
    f = tmp_path / 'station.csv'
    f.write_text('date_time,soil_moisture\n2026-01-01 00:00:00,0.1\n2026-01-01 01:00:00,\n')
    assert read_ismn(str(f)).tolist() == [0.1]


def test_stations_and_scores(tmp_path):
    import pytest
    from insar4sm.ismn import get_ismn_stations, validation_scores
    d = tmp_path / 'NET' / 'StationA'
    d.mkdir(parents=True)
    (d / 'NET_NET_StationA_sm_0.050800_0.050800_Sensor_20260101_20260102.stm').write_text(
        'NET NET StationA 33.0 -115.0 100.0 0.0508 0.0508 Sensor\n'
        '2026/01/01 00:00 0.1000 G M\n2026/01/01 01:00 0.0000 G M\n2026/01/01 02:00 0.3000 G M\n2026/01/01 03:00 0.9000 C03 M\n')
    with pytest.raises(ValueError):
        get_ismn_stations(str(tmp_path), '', max_depth_m=0.05)
    df = get_ismn_stations(str(tmp_path), '', max_depth_m=0.06, min_valid_fraction=0.5)
    assert df.loc[0, 'station'] == 'StationA' and np.allclose(df.loc[0, 'sm'].values, [10, 30])
    assert get_ismn_stations(str(tmp_path), '', max_depth_m=0.06, min_valid_fraction=0.6).empty
    s = validation_scores(np.array([10., 20, 30, np.nan]), np.array([12., 22, 32, 5]))
    assert s['n'] == 3 and np.isclose(s['bias'], 2) and np.isclose(s['ubRMSE'], 0) and np.isclose(s['R'], 1)
