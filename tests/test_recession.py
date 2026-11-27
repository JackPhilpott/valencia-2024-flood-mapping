from datetime import datetime, timedelta

from vfm.acquisitions import Pass, plan_recession

ONSET = datetime(2024, 10, 29, 14, 30)
END = datetime(2024, 11, 16)


def every_12_days(orbit, first, until, coverage=1.0, direction="ASCENDING"):
    out, t = [], first
    while t <= until:
        out.append(Pass(time=t, orbit=orbit, direction=direction, coverage=coverage))
        t += timedelta(days=12)
    return out


def test_recession_plans_every_post_event_pass_with_the_pre_event_baseline():
    ps = every_12_days(103, datetime(2023, 9, 7, 18), datetime(2024, 12, 1))
    plans = plan_recession(ps, ONSET, END, 3, 2023)
    posts = [p.event.post.time.date().isoformat() for p in plans]
    assert posts == ["2024-10-31", "2024-11-12"]
    for p in plans:
        assert [b.time.date().isoformat() for b in p.event.baseline] == ["2024-09-25", "2024-10-07", "2024-10-19"]
        assert all(c.post.time.year == 2023 for c in p.compare)
        assert 1 <= len(p.compare) <= 2
    assert plans[1].hours_after_onset > plans[0].hours_after_onset


def test_recession_skips_orbits_with_too_little_coverage_and_sorts_by_time():
    a = every_12_days(103, datetime(2023, 9, 7, 18), datetime(2024, 12, 1))
    b = every_12_days(8, datetime(2023, 9, 6, 6), datetime(2024, 12, 1), coverage=0.54, direction="DESCENDING")
    c = every_12_days(30, datetime(2023, 9, 3, 17), datetime(2024, 12, 1), coverage=0.3)
    plans = plan_recession(a + b + c, ONSET, END, 3, 2023, min_coverage=0.5)
    assert {p.orbit for p in plans} == {103, 8}
    times = [p.event.post.time for p in plans]
    assert times == sorted(times)
    assert all(ONSET < t < END for t in times)
