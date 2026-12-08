import numpy as np

from src.data.sampling import candidate_blocks, select_blocks

FS_ECG = 500


def _ecg(beat_times, af):
    return np.asarray(beat_times) * FS_ECG, np.asarray(af, dtype=np.int8)


def test_blocks_tile_segment_and_get_af_share():
    t = np.arange(0, 3600, 1.0)                    # 1 beat/s for 1 h
    af = (t[:-1] >= 1200).astype(np.int8)          # AF from 20 min on
    qrs, af = _ecg(t, af)
    # one PPG segment starting 0 s after ECG, 35 min long -> 3 full blocks
    c = candidate_blocks(0.0, qrs, af, [0.0], [35 * 60 * 100], block_s=600, min_beats=300)
    assert [b["a"] for b in c] == [0, 60000, 120000]
    assert [b["block_af"] for b in c] == [0, 0, 1]
    assert c[2]["af_frac"] == 1.0


def test_offset_gaps_and_unknown_labels():
    t = np.arange(0, 3600, 1.0)
    af = np.zeros(len(t) - 1, np.int8)
    af[600:1200] = -1                               # 2nd block unannotated
    qrs, af = _ecg(t, af)
    # PPG starts 600 s after the ECG -> blocks cover ECG [600,1200), [1200,1800)
    c = candidate_blocks(-600.0, qrs, af, [0.0], [2 * 60000], block_s=600, min_beats=300)
    assert [b["a"] for b in c] == [60000]


def test_cap_per_class_and_order():
    cands = [dict(seg=s, a=a, af_frac=float(k), block_af=k)
             for k in (0, 1) for s in range(3) for a in (0, 60000)]
    cands += [dict(seg=9, a=0, af_frac=0.0, block_af=0)]
    sel = select_blocks(cands, np.random.default_rng(0), cap=2)
    assert sum(b["block_af"] == 0 for b in sel) == 2
    assert sum(b["block_af"] == 1 for b in sel) == 2
    assert sel == sorted(sel, key=lambda b: (b["seg"], b["a"]))
    few = select_blocks(cands[:2], np.random.default_rng(0), cap=5)
    assert len(few) == 2                            # fewer than cap -> all
