"""Digital TV: US channel plan and finding GNU Radio's python / grcc."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from hackrf_studio import tv  # noqa: E402


def test_channel_plan():
    assert tv.channel_center(2) == 57e6 and tv.channel_center(4) == 69e6
    assert tv.channel_center(5) == 79e6 and tv.channel_center(6) == 85e6
    assert tv.channel_center(7) == 177e6 and tv.channel_center(13) == 213e6
    assert tv.channel_center(14) == 473e6 and tv.channel_center(36) == 605e6
    assert abs(tv.pilot(14) - 470.309440559e6) < 1


def test_bad_channel():
    try:
        tv.channel_low_edge(37)
    except ValueError:
        return
    raise AssertionError("channel 37 accepted")


if __name__ == "__main__":
    test_channel_plan()
    test_bad_channel()
    print("ok  tv")


def test_log_noise_and_lock_status():
    from hackrf_studio import tv
    assert tv.is_noise("buffer_double_mapped :warning: allocate_buffer: tried to allocate 316 items")
    assert tv.is_noise("bytes.")
    assert not tv.is_noise("soapy: error opening device")
    assert tv.parse_status("hello") is None
    m = tv.LockMonitor(14)

    def line(t, samples, packets=0, bad=0, agc=400):
        return m.feed(tv.parse_status(f"TVSTATUS t={t} samples={samples} agc={agc} packets={packets} bad={bad}"))
    line(1, 0)
    assert m.state == "starting"
    line(10, 0)
    assert m.state == "no_samples"
    m = tv.LockMonitor(14)
    line(1, 12_000_000)
    line(2, 24_000_000)
    assert m.state == "no_lock" and abs(m.msps - 12) < 0.1
    line(3, 30_000_000)
    assert m.state == "slow"
    line(4, 42_000_000, packets=1000, bad=0)
    assert m.state == "locked" and m.good_pct == 100
    line(5, 54_000_000, packets=1500, bad=400)
    assert m.state == "weak"
    msg = line(6, 66_000_000, packets=100, bad=0)      # decoder restarted: counts begin again
    assert m.state == "locked", msg
