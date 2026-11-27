from datetime import datetime, timedelta

import pytest

from vfm.acquisitions import Pass, bracketing, merge_slices, plan_orbits, preceding, same_date_in, search_windows

ONSET = datetime(2024, 10, 29, 14, 30)


def every_12_days(orbit, first, until, coverage=1.0, direction="ASCENDING"):
    out, t = [], first
    while t <= until:
        out.append(Pass(time=t, orbit=orbit, direction=direction, coverage=coverage))
        t += timedelta(days=12)
    return out


def test_merge_slices_keeps_one_pass_per_orbit_and_day_with_first_time():
    scenes = [
        {"time": datetime(2024, 10, 31, 18, 3, 21), "orbit": 103, "direction": "ASCENDING", "coverage": 0.4},
        {"time": datetime(2024, 10, 31, 18, 2, 56), "orbit": 103, "direction": "ASCENDING", "coverage": 0.7},
        {"time": datetime(2024, 11, 1, 6, 2, 7), "orbit": 110, "direction": "DESCENDING", "coverage": 0.6},
    ]
    passes = merge_slices(scenes)
    assert len(passes) == 2
    assert passes[0].time == datetime(2024, 10, 31, 18, 2, 56)
    assert passes[0].coverage == 0.7


def test_preceding_takes_latest_before_and_fails_if_too_few():
    ps = every_12_days(103, datetime(2024, 9, 1, 18), datetime(2024, 11, 30))
    got = preceding(ps, ONSET, 3)
    assert [p.time.date().isoformat() for p in got] == ["2024-09-25", "2024-10-07", "2024-10-19"]
    with pytest.raises(ValueError):
        preceding(ps, datetime(2024, 9, 10), 3)


def test_bracketing_returns_both_neighbours_or_the_exact_pass():
    ps = every_12_days(103, datetime(2023, 10, 13, 18), datetime(2023, 11, 30))
    got = bracketing(ps, datetime(2023, 10, 31, 18))
    assert [p.time.day for p in got] == [25, 6]
    exact = bracketing(ps, datetime(2023, 10, 25, 18))
    assert [p.time.day for p in exact] == [25]


def test_same_date_handles_29_february():
    assert same_date_in(2023, datetime(2024, 2, 29, 6)) == datetime(2023, 2, 28, 6)


def test_plan_maps_first_post_event_pass_within_window_and_coverage():
    a = every_12_days(103, datetime(2023, 9, 1, 18), datetime(2024, 12, 1))
    b = every_12_days(110, datetime(2023, 9, 2, 6), datetime(2024, 12, 1), coverage=0.6, direction="DESCENDING")
    c = every_12_days(8, datetime(2023, 9, 6, 6), datetime(2024, 12, 1), coverage=0.3, direction="DESCENDING")
    plans = plan_orbits(a + b + c, ONSET, 3, 72, 2023, min_coverage=0.5)
    assert sorted(p.orbit for p in plans) == [103, 110]  # orbit 8 covers too little
    times = [p.event.post.time for p in plans]
    assert times == sorted(times)
    for p in plans:
        assert p.event.post.time > ONSET
        assert len(p.event.baseline) == 3 and all(b.time < ONSET for b in p.event.baseline)
        assert p.mapped == (p.hours_after_onset <= 72)
        assert 1 <= len(p.compare) <= 2
        for c in p.compare:
            assert c.post.time.year == 2023
            assert len(c.baseline) == 3 and max(c.baseline).time < c.post.time


def test_plan_does_not_map_late_orbits():
    late = every_12_days(30, datetime(2023, 9, 3, 17), datetime(2024, 12, 1))
    late = [p for p in late if not (ONSET < p.time < ONSET + timedelta(days=5))]
    plans = plan_orbits(late, ONSET, 3, 72, 2023)
    assert plans and not plans[0].mapped


def test_search_windows_shift_to_comparison_year():
    (a0, a1), (b0, b1) = search_windows(ONSET, 60, 12, 2023)
    assert a0.year == 2023 and b0.year == 2024
    assert (b1 - b0) == (a1 - a0) == timedelta(days=72)
