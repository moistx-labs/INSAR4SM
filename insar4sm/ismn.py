#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Reads in-situ soil moisture that the user downloaded from the International Soil Moisture Network.

ISMN data cannot be redistributed (https://ismn.earth/en/terms-and-conditions/), so InSAR4SM ships
none: every user downloads the station data with their own ISMN account.
"""
from __future__ import annotations
import os
import glob
import zipfile
import numpy as np
import pandas as pd


def read_ismn(filename:str)->pd.Series:
    """Reads the hourly soil moisture of one ISMN sensor.

    Args:
        filename (str): ISMN .stm file ("Header+values" format, only values flagged G are kept), or a CSV with columns date_time, soil_moisture

    Returns:
        pd.Series: volumetric soil moisture (m3/m3) indexed by UTC time
    """
    if str(filename).lower().endswith('.stm'):
        with open(filename) as f:
            next(f) # station header
            rows = [line.split() for line in f if line.strip()]
        rows = [r for r in rows if r[3] == 'G']
        index = pd.to_datetime([r[0] + ' ' + r[1] for r in rows], format='%Y/%m/%d %H:%M')
        sm = pd.Series([float(r[2]) for r in rows], index=index, name='soil_moisture')
    else:
        sm = pd.read_csv(filename, parse_dates=['date_time']).set_index('date_time')['soil_moisture']
    sm.index.name = 'date_time'
    return sm.sort_index().dropna()


def get_ismn_stations(ismn_file:str, out_dir:str, max_depth_m:float = 0.05, min_valid_fraction:float = 0.5)->pd.DataFrame:
    """Extracts an ISMN download and reads the soil moisture of every station (see read_ismn).

    Zero values are dropped too, since a failed sensor may report zeros that still pass the quality control.

    Args:
        ismn_file (str): path of the ISMN zip file (or of an already extracted folder)
        out_dir (str): folder where the zip file is extracted
        max_depth_m (float, optional): only sensors with upper depth at or above this value are kept. Defaults to 0.05.
        min_valid_fraction (float, optional): sensors with a smaller fraction of valid (flagged G, non-zero) records are dropped. Defaults to 0.5.

    Returns:
        pd.DataFrame: one row per sensor with station, lat, lon, depth (m) and its hourly soil moisture series (sm, %)
    """
    if os.path.isdir(ismn_file):
        out_dir = ismn_file
    else:
        with zipfile.ZipFile(ismn_file) as z:
            z.extractall(out_dir)
    stations = []
    for stm_file in sorted(glob.glob(os.path.join(out_dir, '**', '*_sm_*.stm'), recursive=True)):
        with open(stm_file) as f:
            header = f.readline().split()
            n_records = sum(1 for line in f if line.strip())
        sm = read_ismn(stm_file)
        sm = sm[sm > 0] * 100
        stations.append((header[2], float(header[3]), float(header[4]), float(header[6]), sm, len(sm) / max(n_records, 1)))
    stations_df = pd.DataFrame(stations, columns=['station', 'lat', 'lon', 'depth', 'sm', 'valid_fraction'])
    if stations_df.empty:
        raise ValueError('No ISMN soil moisture files (*_sm_*.stm) in {}'.format(out_dir))
    # some networks install sensors in inches (e.g. SCAN: 2 in = 0.0508 m), just below max_depth_m = 0.05
    if not (stations_df['depth'] <= max_depth_m).any():
        raise ValueError('No sensor at or above max_depth_m = {} m. Upper depths in {}: {}'.format(
            max_depth_m, out_dir, sorted(stations_df['depth'].unique())))
    stations_df = stations_df[stations_df['depth'] <= max_depth_m]
    for station, fraction in zip(stations_df['station'], stations_df['valid_fraction']):
        if fraction < min_valid_fraction:
            print('Dropping station {}: only {:.0%} of its records are valid'.format(station, fraction))
    return stations_df[stations_df['valid_fraction'] >= min_valid_fraction].drop(columns='valid_fraction').reset_index(drop=True)


def validation_scores(insitu:np.array, insar:np.array)->dict:
    """Agreement of InSAR4SM estimations with in situ soil moisture (both in %).

    Args:
        insitu (np.array): in situ soil moisture
        insar (np.array): InSAR4SM soil moisture at the same times

    Returns:
        dict: number of pairs, RMSE, unbiased RMSE, bias (InSAR4SM - in situ), Pearson R
    """
    ok = np.isfinite(insitu) & np.isfinite(insar)
    x, y = insitu[ok], insar[ok]
    if ok.sum() < 3:
        return {'n': int(ok.sum()), 'RMSE': np.nan, 'ubRMSE': np.nan, 'bias': np.nan, 'R': np.nan}
    return {'n': int(ok.sum()),
            'RMSE': np.sqrt(np.mean((y - x)**2)),
            'ubRMSE': np.sqrt(np.mean(((y - y.mean()) - (x - x.mean()))**2)),
            'bias': np.mean(y - x),
            'R': np.corrcoef(x, y)[0, 1]}
