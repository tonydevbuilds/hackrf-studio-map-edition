"""Self-tests for the analog FPV video decoder (no hardware needed).

    python -m pytest -q tests/test_fpv.py      or      python tests/test_fpv.py
"""
import os
import sys
import threading
import time

import numpy as np
from scipy import signal

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from hackrf_studio import fpv  # noqa: E402

RNG = np.random.default_rng(20261220)
_CLEAN = {}


def clean_signal(std, fs, nframes=3, dev=4e6, invert=False, audio=None, picture=None):
    """FM test-pattern video at 0 Hz (cached: several tests reuse it)."""
    key = (std, fs, nframes, dev, invert, audio, picture is None)
    if key not in _CLEAN:
        src = fpv.test_pattern(0.7) if picture is None else picture
        x = fpv.fm_video_modulate([src] * nframes, fs, std, dev, invert, audio_subcarrier_hz=audio)
        _CLEAN[key] = (x, src)
    return _CLEAN[key]


def capture(x, fs, cnr_db=15.0, offset=700e3):
    """What the HackRF would hand us: carrier `offset` Hz off, white noise giving
    `cnr_db` in the ~0.75*fs analog bandwidth, then that analog filter."""
    n = x.size
    y = x * np.exp(2j * np.pi * (offset / fs) * np.arange(n)).astype(np.complex64)
    if cnr_db is not None:
        sigma = np.sqrt(1.0 / (0.75 * 10 ** (cnr_db / 10.0)) / 2.0)
        y = y + (RNG.standard_normal(n) + 1j * RNG.standard_normal(n)).astype(np.complex64) * np.float32(sigma)
    taps = signal.firwin(63, 0.75)
    return signal.oaconvolve(y, taps, mode="same").astype(np.complex64)


def feed(dec, x, fs, start=0, seconds=0.16):
    """Feed `seconds` of contiguous 20 ms blocks from `start` (the frames repeat, so
    the signal wraps around seamlessly), running the decoder after each block."""
    blk = int(0.02 * fs)
    made = 0
    for k in range(int(round(seconds / 0.02))):
        i = start + k * blk
        dec.process(np.take(x, np.arange(i, i + blk), mode="wrap"))
        made += dec.run_once()
    return made


def resize(img, h, w):
    """Separable linear-interpolation resize (float64)."""
    img = np.asarray(img, np.float64)
    if img.ndim == 3:
        img = img.mean(axis=2)
    ys = np.clip((np.arange(h) + 0.5) * img.shape[0] / h - 0.5, 0, img.shape[0] - 1)
    xs = np.clip((np.arange(w) + 0.5) * img.shape[1] / w - 0.5, 0, img.shape[1] - 1)
    y0 = np.minimum(ys.astype(int), img.shape[0] - 2)
    x0 = np.minimum(xs.astype(int), img.shape[1] - 2)
    fy, fx = (ys - y0)[:, None], (xs - x0)[None, :]
    a = img[y0][:, x0] * (1 - fx) + img[y0][:, x0 + 1] * fx
    b = img[y0 + 1][:, x0] * (1 - fx) + img[y0 + 1][:, x0 + 1] * fx
    return a * (1 - fy) + b * fy


def picture_corr(frame, src):
    a = resize(frame, 120, 160)
    b = resize(src, 120, 160)
    a, b = a - a.mean(), b - b.mean()
    return float((a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum() + 1e-12))


def check_decode(std, fs, invert=False, dev=4e6, audio=None, cnr_db=15.0, offset=700e3, **kw):
    x, src = clean_signal(std, fs, 3, dev, invert, audio)
    y = capture(x, fs, cnr_db, offset)
    start = int(RNG.integers(0, int(fs / 30)))
    dec = fpv.VideoDecoder(fs, threaded=False, **kw)
    made = feed(dec, y, fs, start)
    assert made >= 3, made
    frame = dec.take_frame()
    st = dec.stats()
    sp = fpv.SPECS[std]
    assert frame is not None and frame.dtype == np.uint8 and frame.shape == (sp.rows, sp.width), frame
    c = picture_corr(frame, src)
    assert c > 0.9, (std, fs, invert, c, st)
    assert st["locked"] and st["standard"] == std and st["inverted"] == invert, st
    assert abs(st["line_rate_hz"] - 1.0 / sp.H) < 3.0, st
    assert st["quality_db"] is not None and st["quality_db"] > 12.0, st
    assert -3.0 < st["carrier_db"] < 3.0, st
    assert dec.take_frame() is None          # nothing new since the last take
    return dec, c


# ---------------------------------------------------------------------------
# channel tables, test pattern, modulator
# ---------------------------------------------------------------------------
def test_channel_tables():
    names = list(fpv.BANDS)
    assert len(names) == 13 and names[0] == "5.8G Band A" and names[-1] == "900 MHz"
    assert [lbl for lbl, _ in fpv.BANDS["5.8G Raceband"]] == [f"R{i}" for i in range(1, 9)]
    assert fpv.BANDS["5.8G Raceband"][0] == ("R1", 5658e6)
    assert fpv.BANDS["5.8G Fatshark/ImmersionRC"][3] == ("F4", 5800e6)
    assert ("1.2G 1080", 1080e6) in fpv.BANDS["1.2-1.3G"]
    assert [hz for _, hz in fpv.BANDS["900 MHz"]] == [910e6, 980e6]
    chans = fpv.all_channels()
    assert len(chans) == 6 * 8 + 3 * 8 + 4 + 8 + 13 + 2
    assert chans[0] == ("5.8G Band A", "A1", 5865e6)
    for band, label, hz in chans:
        grp = fpv.BAND_GROUP[band]
        lo, hi = fpv.BAND_RANGES[grp]
        assert lo <= hz <= hi, (band, label, hz)
    assert list(fpv.BAND_RANGES) == ["900 MHz", "1.2–1.3 GHz", "2.4 GHz", "3.3 GHz", "5.8 GHz"]
    assert fpv.find_channel(5806.4e6) == ("5.8G Raceband", "R5")
    assert fpv.find_channel(5880e6) == ("5.8G Fatshark/ImmersionRC", "F8")   # also R7: first wins
    assert fpv.find_channel(5865.6e6) == ("5.8G Band B", "B8")            # nearest wins
    assert fpv.find_channel(1081e6) == ("1.2-1.3G", "1.2G 1080")
    assert fpv.find_channel(911e6) == ("900 MHz", "0.9G 910")
    assert fpv.find_channel(2437e6) is None
    assert fpv.find_channel(5900e6, tol=1e6) is None
    assert fpv.find_channel(5904e6, tol=1.5e6) == ("5.8G Band E", "E6")


def test_test_pattern_is_live_and_cheap():
    a = fpv.test_pattern(0.0)
    b = fpv.test_pattern(0.5)
    assert a.shape == (480, 640) and a.dtype == np.uint8
    assert np.mean(a != b) > 0.002                    # moving box and radar hand
    assert a.std() > 50                               # bars, circle: lots of contrast
    assert fpv.test_pattern(1.0, 320, 240).shape == (240, 320)
    t = time.perf_counter()
    for i in range(20):
        fpv.test_pattern(i / 30.0)
    assert (time.perf_counter() - t) / 20 < 0.02


def test_composite_timing():
    fs = 20e6
    for std in ("NTSC", "PAL"):
        sp = fpv.SPECS[std]
        pic = np.full((sp.rows, 640), 255, np.uint8)
        c = fpv.composite_video([pic, pic], fs, std)
        assert c.size == round(2 * sp.lines * sp.H * fs)
        sync = c < 0.5 * sp.lvl_blank
        edges = np.flatnonzero(sync[1:] & ~sync[:-1]) + 1
        dt = np.diff(edges) / fs
        # every pulse starts on the half-line grid
        grid = (edges - edges[0]) / fs / (sp.H / 2)
        assert np.max(np.abs(grid - np.round(grid))) < 0.01
        assert abs(np.median(dt) - sp.H) < 1e-7
        widths = np.array([np.argmin(sync[e:e + 2000]) for e in edges[:-1]]) / fs
        n_eq = np.sum(np.abs(widths - sp.eq_w) < 0.3e-6)
        n_broad = np.sum(np.abs(widths - sp.broad_w) < 0.5e-6)
        n_h = np.sum(np.abs(widths - sp.hsync_w) < 0.3e-6)
        per_field_eq = 12 if std == "NTSC" else 10
        assert abs(n_eq - 4 * per_field_eq) <= 1, (std, n_eq)          # 2 frames = 4 fields
        assert abs(n_broad - 4 * sp.nbroad) <= 1, (std, n_broad)
        assert n_h > 2 * (sp.lines - 20), (std, n_h)
        assert abs(np.max(c) - 1.0) < 0.12 and abs(np.min(c)) < 0.12     # band-limited edges ring a little


def test_modulator_speed_and_levels():
    fs = 20e6
    frames = [fpv.test_pattern(i / 29.97) for i in range(2)]
    t = time.process_time()
    x = fpv.fm_video_modulate(frames, fs, "NTSC", 6e6)
    took = time.process_time() - t
    assert x.dtype == np.complex64 and x.size == round(2 * 525 * fpv.SPECS["NTSC"].H * fs)
    assert np.allclose(np.abs(x[:1000]), 1.0, atol=1e-3)
    f = np.angle(x[1:] * np.conj(x[:-1])) * fs / (2 * np.pi)
    lo, hi = np.percentile(f, [2, 99.5])
    assert abs(lo + 3e6) < 0.1e6 and abs(hi - 3e6) < 0.3e6          # sync tip -dev/2, white +dev/2
    fi = np.angle(fpv.fm_video_modulate(frames[:1], fs, "NTSC", 6e6, invert=True)[1:2000])
    assert np.allclose(np.diff(np.unwrap(fi)), -np.angle(x[2:2000] * np.conj(x[1:1999])), atol=1e-3)
    assert took < 3.0, took                       # ~0.3 s here; the simulator makes it once


# ---------------------------------------------------------------------------
# decoding
# ---------------------------------------------------------------------------
def test_ntsc_20msps_noisy_offset_with_audio():
    dec, c = check_decode("NTSC", 20e6, audio=6.5e6)
    assert dec.stats()["quality_db"] > 18.0


def test_pal_16msps_inverted():
    check_decode("PAL", 16e6, invert=True, dev=6e6)


def test_ntsc_16msps_inverted_small_deviation():
    check_decode("NTSC", 16e6, invert=True, dev=3e6)


def test_pal_20msps_large_deviation_forced_settings():
    check_decode("PAL", 20e6, dev=12e6, standard="PAL", invert=False)


def test_forced_wrong_standard_does_not_lock():
    x, _ = clean_signal("NTSC", 20e6)
    dec = fpv.VideoDecoder(20e6, standard="PAL", threaded=False)
    feed(dec, capture(x, 20e6), 20e6)
    assert not dec.stats()["locked"]


def test_interlace_order():
    for std, fs in (("NTSC", 20e6), ("PAL", 16e6)):
        sp = fpv.SPECS[std]
        pic = np.zeros((sp.rows, 640), np.uint8)
        pic[::2] = 200                                    # row 0 bright, row 1 dark, ...
        x = fpv.fm_video_modulate([pic] * 2, fs, std)
        dec = fpv.VideoDecoder(fs, threaded=False)
        f = dec.decode(x[12345:]).astype(float)
        assert dec.stats()["locked"]
        assert f[::2, 50:-50].mean() > 180 and f[1::2, 50:-50].mean() < 20, std
        assert abs(f[::2, 50:-50].mean() - 200) < 8          # levels from sync tip and back porch


def test_offset_hz_and_decode_api():
    fs = 20e6
    x, src = clean_signal("NTSC", fs)
    y = capture(x, fs, 18.0, offset=3.2e6)
    dec = fpv.VideoDecoder(fs, threaded=False)
    dec.offset_hz = 3.2e6
    f = dec.decode(y[100000:])
    assert dec.stats()["locked"] and picture_corr(f, src) > 0.9


def test_gap_recovers():
    fs = 20e6
    x, src = clean_signal("NTSC", fs)
    y = capture(x, fs)
    dec = fpv.VideoDecoder(fs, threaded=False)
    blk = int(0.02 * fs)
    feed(dec, y, fs, 0, 0.1)
    assert dec.stats()["locked"]
    assert dec.take_frame() is not None
    # one block, a drop, then the stream continues somewhere else
    dec.process(y[700000:700000 + blk])
    dec.gap()
    jump = 1234567
    dec.process(y[jump:jump + blk])
    assert not dec.run_once()            # less than a frame since the gap: wait
    made = feed(dec, y, fs, jump + blk, 0.08)
    assert made >= 1
    f = dec.take_frame()
    assert f is not None and picture_corr(f, src) > 0.9
    assert dec.stats()["locked"]


def test_noise_and_junk_do_not_lock():
    fs = 16e6
    dec = fpv.VideoDecoder(fs, threaded=False)
    noise = (RNG.standard_normal(int(0.12 * fs)) + 1j * RNG.standard_normal(int(0.12 * fs))).astype(np.complex64)
    made = feed(dec, noise * np.float32(0.1), fs)
    st = dec.stats()
    assert made >= 1 and not st["locked"] and st["quality_db"] is None, st
    f = dec.take_frame()
    assert f is not None and f.dtype == np.uint8          # free-running "snow"
    # silence, a lone carrier, tiny and odd-sized blocks: no exceptions
    dec.process(np.zeros(int(0.06 * fs), np.complex64))
    dec.run_once()
    dec.process(np.ones(int(0.06 * fs), np.complex128))
    dec.run_once()
    for n in (0, 1, 7, 1000):
        dec.process(np.ones(n, np.complex64))
        dec.run_once()
    assert dec.decode(np.zeros(100, np.complex64)) is not None
    assert not dec.stats()["locked"]
    dec.close()


def test_audio_subcarrier_tone():
    fs = 20e6
    x, _ = clean_signal("NTSC", fs, audio=6.5e6)
    y = capture(x, fs, 20.0)
    dec = fpv.VideoDecoder(fs, threaded=False)
    dec.audio_subcarrier_hz = 6.5e6
    feed(dec, y, fs, 0, 0.3)
    a = dec.take_audio()
    assert a.dtype == np.float32 and a.size > 0.1 * 48000
    seg = a[-4800:]
    spec = np.abs(np.fft.rfft(seg * np.hanning(seg.size)))
    peak = np.argmax(spec[5:]) + 5
    assert abs(peak * 48000 / seg.size - 1000) < 30, peak
    assert dec.take_audio().size == 0
    dec.audio_subcarrier_hz = None
    feed(dec, y, fs, 0, 0.06)
    assert dec.take_audio().size == 0


BARS = np.array([[191, 191, 191], [191, 191, 0], [0, 191, 191], [0, 191, 0],
                 [191, 0, 191], [191, 0, 0], [0, 0, 191], [0, 0, 0]], np.uint8)     # 75 % colour bars


def colour_picture(rows, width=640):
    img = np.zeros((rows, width, 3), np.uint8)
    img[: rows // 2] = BARS[np.arange(width) * 8 // width][None]
    ramp = np.arange(width) * 255 // width
    img[rows // 2:, :, 0] = ramp
    img[rows // 2:, :, 1] = 128
    img[rows // 2:, :, 2] = 255 - ramp
    return img


def test_colour_ntsc_and_pal():
    # (PAL colour wants 20 Msps: at 16 Msps a carrier 0.7 MHz off puts one set of 4.43 MHz
    # chroma sidebands on the edge of the HackRF's ~12 MHz analog filter.)
    for std, fs, invert, dev in (("NTSC", 16e6, False, 4e6), ("PAL", 20e6, True, 6e6)):
        sp = fpv.SPECS[std]
        pic = colour_picture(sp.rows)
        x = fpv.fm_video_modulate([pic] * 2, fs, std, dev, invert)
        dec = fpv.VideoDecoder(fs, color=True, threaded=False)
        f = dec.decode(capture(x, fs, 22.0)[int(RNG.integers(0, 300000)):])
        st = dec.stats()
        assert st["locked"] and st["standard"] == std and st["inverted"] == invert, st
        assert f.shape == (sp.rows, sp.width, 3) and f.dtype == np.uint8
        w = sp.width
        for i, want in enumerate(BARS):
            got = f[30:sp.rows // 2 - 30, int((i + 0.2) * w / 8):int((i + 0.8) * w / 8)].reshape(-1, 3).mean(0)
            assert np.abs(got - want).max() < 30, (std, i, got, want)
        assert picture_corr(f, pic) > 0.9


def test_colour_killer_on_black_and_white_camera():
    x, src = clean_signal("PAL", 16e6)
    dec = fpv.VideoDecoder(16e6, color=True, threaded=False)
    f = dec.decode(capture(x, 16e6)[54321:])
    assert dec.stats()["locked"] and f.ndim == 3
    assert np.array_equal(f[..., 0], f[..., 1]) and np.array_equal(f[..., 1], f[..., 2])
    assert picture_corr(f, src) > 0.9


def test_threaded_worker_rate_limit_and_close():
    fs = 16e6
    x, src = clean_signal("PAL", fs, 3)
    y = capture(x, fs)
    dec = fpv.VideoDecoder(fs, max_fps=8.0)
    blk = int(0.02 * fs)
    got = []
    t0 = time.monotonic()
    for k in range(40):                                   # 0.8 s of signal in ~real time
        dec.process(np.take(y, np.arange(k * blk, (k + 1) * blk), mode="wrap"))
        f = dec.take_frame()
        if f is not None:
            got.append(f)
        time.sleep(max(0.0, t0 + (k + 1) * 0.02 - time.monotonic()))
    deadline = time.monotonic() + 3.0
    while not dec.stats()["locked"] and time.monotonic() < deadline:
        time.sleep(0.05)
    f = dec.take_frame()
    if f is not None:
        got.append(f)
    st = dec.stats()
    dec.close()
    assert dec._thread is None and not any(t.name == "fpv-video" and t.is_alive() for t in threading.enumerate())
    assert st["locked"] and st["standard"] == "PAL", st
    assert 1 <= len(got) <= 9, len(got)                   # <= 8 fps over ~0.8 s
    assert picture_corr(got[-1], src) > 0.9
    assert st["fps"] <= 9.0, st


def test_cpu_budget():
    """process() must be a cheap copy; decoding a frame should take well under 40 ms here."""
    fs = 20e6
    x, _ = clean_signal("NTSC", fs)
    y = capture(x, fs)
    dec = fpv.VideoDecoder(fs, threaded=False)
    blk = int(0.02 * fs)
    t = []
    for i in range(0, 5 * blk, blk):
        c = time.perf_counter()
        dec.process(y[i:i + blk])
        t.append(time.perf_counter() - c)
    dec.run_once()
    cpu = []
    for k in range(5):
        c = time.thread_time()
        dec.decode(y[k * 10007:])
        cpu.append(time.thread_time() - c)
    print(f"process() median {np.median(t) * 1e3:.2f} ms / 400k block; "
          f"decode median {np.median(cpu) * 1e3:.1f} ms / frame")
    assert np.median(t) < 0.01            # 2 ms on the dev machine; loose for slow CI
    assert np.median(cpu) < 0.2           # ~20 ms on the dev machine


def test_auto_scan_state_machine():
    """Auto-scan: candidate above the noise -> try -> watch on lock -> back to scan when
    the picture is gone; carriers that never lock and Next both skip the channel."""
    from hackrf_studio import fpvscan as S
    chans = [("A1", 5865e6), ("F4", 5800e6), ("R1", 5658e6), ("1.2G 1280", 1280e6)]
    a = S.FpvAutoScan(chans)
    t = 100.0
    assert a.sweep_channels(t) == chans and a.state == "scan"
    res = [("A1", 5865e6, -80, 2.0), ("F4", 5800e6, -40, 35.0), ("R1", 5658e6, -60, 12.0)]
    assert a.pick(res, S.MIN_MEASURED - 1, False, t) is None          # too few measured yet
    cand = a.pick(res, S.MIN_MEASURED, False, t)
    assert cand == ("F4", 5800e6, 35.0)                               # strongest first
    a.start_try(cand, t)
    assert a.state == "try" and a.on_stats({"locked": False}, t + 1) is None
    assert a.on_stats({"locked": True, "standard": "NTSC"}, t + 1.5) is None
    assert a.state == "watch" and len(a.hits) == 1 and a.hits[0]["standard"] == "NTSC"
    assert "watching F4" in a.describe()
    assert a.on_stats({"locked": False}, t + 1.5 + S.LOST_S - 0.5) is None   # brief dropout
    assert a.on_stats({"locked": False}, t + 1.5 + S.LOST_S + 0.5) == "scan"  # gone
    assert a.state == "scan" and a.current is None
    t2 = t + 6
    order = a.sweep_channels(t2)                    # F4 skipped briefly, sweep resumes after it
    assert order == [("R1", 5658e6), ("1.2G 1280", 1280e6), ("A1", 5865e6)]
    # a carrier with no picture is skipped for a while
    cand = a.pick(res, 3, True, t2)
    assert cand == ("R1", 5658e6, 12.0)             # F4 is still skipped
    a.start_try(cand, t2)
    assert a.on_stats(None, t2 + S.TRY_S + 0.1) == "scan"
    assert a.pick(res, 3, True, t2 + 1) is None and a.sweeps == 1
    assert ("R1", 5658e6) not in a.sweep_channels(t2 + 1)
    assert ("R1", 5658e6) in a.sweep_channels(t2 + S.TRY_S + S.NOT_VIDEO_SKIP_S + 1)
    # Next skips the feed being watched
    t3 = t2 + 200
    a.sweep_channels(t3)
    a.start_try(("F4", 5800e6, 35.0), t3)
    a.on_stats({"locked": True}, t3 + 0.5)
    assert a.next(t3 + 1) == "scan" and ("F4", 5800e6) not in a.sweep_channels(t3 + 2)
    # everything skipped: sweep them all anyway
    b = S.FpvAutoScan(chans[:1])
    b.start_try(("A1", 5865e6, 20.0), t)
    b.next(t)
    assert b.sweep_channels(t + 1) == chans[:1]


def test_auto_scan_takes_turns():
    from hackrf_studio import fpvscan as S
    a = S.FpvAutoScan([("F4", 5800e6), ("1.2G 1280", 1280e6)], cycle_s=15)
    a.start_try(("F4", 5800e6, 30.0), 0.0)
    a.on_stats({"locked": True}, 0.5)
    assert a.on_stats({"locked": True}, 10.0) is None
    assert a.on_stats({"locked": True}, 16.0) == "scan"            # its turn is over
    assert ("F4", 5800e6) not in a.sweep_channels(17.0)
    assert ("F4", 5800e6) in a.sweep_channels(16.0 + S.CYCLE_SKIP_S + 1)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok ", name)
    print("ok")
