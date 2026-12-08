import h5py
import numpy as np
import pytest

from src.data.zenodo import (_subject, clock_seconds, load_ecg, load_ppg, open_h5,
                             ppg_info, read_ppg, zenodo_url)


def _char(s):
    return np.array([ord(c) for c in s], dtype=np.uint16).reshape(-1, 1)


def _cell(f, name, values):
    refs = []
    for i, v in enumerate(values):
        f[f"#refs#/{name}{i}"] = v
        refs.append(f[f"#refs#/{name}{i}"].ref)
    f.create_dataset(name, data=np.array(refs, dtype=h5py.ref_dtype).reshape(-1, 1))


def test_clock_seconds():
    assert clock_seconds("01", "00:00:01") == 1.0
    assert clock_seconds("02", "08:14:50.610") == pytest.approx(86400 + 29690.61)


def test_load_ecg(tmp_path):
    p = tmp_path / "006_ECG.mat"
    with h5py.File(p, "w") as f:
        f["QRSindex"] = np.array([[131.0], [631.0], [1131.0]])
        f["rr"] = np.array([[1.0], [1.0]])
        f["AF_annotation"] = np.array([[0.0], [np.nan]])
        f["recording_startday"] = _char("01")
        f["recording_starttime"] = _char("13:54:25")
    e = load_ecg(p)
    assert e.subject == "006"
    assert e.qrs.tolist() == [130, 630, 1130]
    assert e.af.tolist() == [0, -1]                    # NaN label -> unknown
    assert e.start_s == clock_seconds("01", "13:54:25")


def _write_ppg(p):
    with h5py.File(p, "w") as f:
        _cell(f, "recording_startday", [_char("01"), _char("02")])
        _cell(f, "recording_starttime", [_char("14:00:00.500"), _char("08:00:00")])
        _cell(f, "sync_method", [_char("beat"), _char("coarse")])
        _cell(f, "PPG_GREEN", [np.arange(4.0).reshape(1, -1), np.arange(6.0).reshape(1, -1)])
        for k, a in enumerate("XYZ"):
            _cell(f, f"Accelerometer_{a}", [np.full((1, 2), k), np.arange(3.0).reshape(1, -1) + k])


def test_load_ppg(tmp_path):
    p = tmp_path / "006_PPG.mat"
    _write_ppg(p)
    segs = load_ppg(p)
    assert [s.sync for s in segs] == ["beat", "coarse"]
    assert segs[0].start_s == clock_seconds("01", "14:00:00.500")
    assert segs[1].green.tolist() == list(range(6))
    assert segs[1].acc.shape == (3, 3)
    assert segs[0].acc[0].tolist() == [0, 1, 2]


def test_ppg_info_and_range(tmp_path):
    p = tmp_path / "006_PPG.mat"
    _write_ppg(p)
    with open_h5(p) as f:
        info = ppg_info(f)
        assert [(i.index, i.sync, i.n) for i in info] == [(0, "beat", 4), (1, "coarse", 6)]
        seg = read_ppg(f, info[1], 2, 6)
    assert seg.green.tolist() == [2, 3, 4, 5]
    assert seg.start_s == info[1].start_s + 2 / 100
    assert seg.acc[:, 0].tolist() == [1, 2]                # acc at half the PPG rate


def test_subject_from_path_or_url():
    assert _subject("data/zenodo_ppg_af/006_ECG.mat") == "006"
    assert _subject(zenodo_url("012_PPG.mat")) == "012"
