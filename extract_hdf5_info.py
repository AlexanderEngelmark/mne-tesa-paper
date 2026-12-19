#!/usr/bin/env python
"""Helper script for R: extract ch_names and times from a MATLAB v7.3 HDF5 file."""
import h5py
import json
import sys

path = sys.argv[1]
with h5py.File(path, "r") as f:
    ch_names = ["".join(chr(int(c)) for c in f[ref][:].flatten()) for ref in f["ch_names"][:, 0]]
    times = f["times"][:].flatten().tolist()
    good_epochs = f["good_epochs"][:].flatten().astype(int).tolist()
    # data shape in h5py: (trials, times, channels)
    data_shape = list(f["data"].shape)

print(json.dumps({
    "ch_names": ch_names,
    "times": times,
    "good_epochs": good_epochs,
    "data_shape": data_shape,
}))
