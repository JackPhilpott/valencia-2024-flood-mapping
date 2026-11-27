"""Which Sentinel-1 passes to use: the pre-registered selection rule, as pure functions."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timedelta


@dataclass(frozen=True, order=True)
class Pass:
    """All slices of one relative orbit on one day, merged (time = start of the first slice, UTC)."""

    time: datetime
    orbit: int
    direction: str = ""
    coverage: float = 1.0  # share of the study area inside the pass footprint

    @property
    def tag(self) -> str:
        return f"o{self.orbit:03d}_{self.time:%Y%m%d}"


@dataclass
class PairPlan:
    post: Pass
    baseline: list[Pass]


@dataclass
class OrbitPlan:
    orbit: int
    direction: str
    event: PairPlan
    hours_after_onset: float
    mapped: bool
    compare: list[PairPlan] = field(default_factory=list)

    def passes(self) -> list[Pass]:
        """Every pass this orbit needs, without duplicates, oldest first."""
        seen = {self.event.post, *self.event.baseline}
        for pair in self.compare:
            seen |= {pair.post, *pair.baseline}
        return sorted(seen)


def merge_slices(scenes: list[dict]) -> list[Pass]:
    """Group scene records ({'time', 'orbit', 'direction', ...}) into one Pass per orbit and UTC day."""
    groups: dict[tuple[int, str], list[dict]] = {}
    for s in scenes:
        groups.setdefault((s["orbit"], s["time"].strftime("%Y-%m-%d")), []).append(s)
    passes = []
    for items in groups.values():
        first = min(items, key=lambda s: s["time"])
        coverage = max(s.get("coverage", 1.0) for s in items)
        passes.append(Pass(time=first["time"], orbit=first["orbit"], direction=first["direction"], coverage=coverage))
    return sorted(passes)


def preceding(passes: list[Pass], before: datetime, count: int) -> list[Pass]:
    """The `count` latest passes strictly before `before` (all from the list given)."""
    earlier = sorted(p for p in passes if p.time < before)
    if len(earlier) < count:
        raise ValueError(f"only {len(earlier)} passes before {before:%Y-%m-%d}, need {count}")
    return earlier[-count:]


def bracketing(passes: list[Pass], target: datetime) -> list[Pass]:
    """The last pass at or before `target` and the first pass at or after it (one pass if it is exact)."""
    before = [p for p in passes if p.time <= target]
    after = [p for p in passes if p.time >= target]
    chosen = []
    if before:
        chosen.append(max(before))
    if after and (not chosen or min(after) != chosen[0]):
        chosen.append(min(after))
    return chosen


def same_date_in(year: int, t: datetime) -> datetime:
    try:
        return t.replace(year=year)
    except ValueError:  # 29 February
        return t.replace(year=year, day=28)


def plan_orbits(
    passes: list[Pass],
    onset: datetime,
    baseline_count: int,
    map_within_hours: float,
    compare_year: int,
    min_coverage: float = 0.999,
) -> list[OrbitPlan]:
    """Apply the selection rule to every relative orbit that fully covers the study area.

    Event pair: the first pass after onset, against the median of the `baseline_count` passes before it.
    The orbit is mapped if that first pass is within `map_within_hours` of onset. Comparison pairs: the
    same-orbit passes in `compare_year` that bracket the same calendar date, each with its own baseline.
    """
    plans = []
    for orbit in sorted({p.orbit for p in passes}):
        own = [p for p in passes if p.orbit == orbit and p.coverage >= min_coverage]
        after = [p for p in own if p.time > onset]
        if not after:
            continue
        post = min(after)
        event = PairPlan(post=post, baseline=preceding(own, onset, baseline_count))
        hours = (post.time - onset).total_seconds() / 3600
        target = same_date_in(compare_year, post.time)
        compare = []
        in_year = [p for p in own if p.time.year == compare_year]
        for cpost in bracketing(in_year, target):
            compare.append(PairPlan(post=cpost, baseline=preceding(own, cpost.time, baseline_count)))
        plans.append(
            OrbitPlan(
                orbit=orbit,
                direction=post.direction,
                event=event,
                hours_after_onset=round(hours, 1),
                mapped=hours <= map_within_hours,
                compare=compare,
            )
        )
    return sorted(plans, key=lambda p: p.event.post.time)


def search_windows(onset: datetime, days_before: int, days_after: int, compare_year: int) -> list[tuple[datetime, datetime]]:
    """Date windows to list scenes in: around the event, and the same window in the comparison year."""
    start, end = onset - timedelta(days=days_before), onset + timedelta(days=days_after)
    shift = same_date_in(compare_year, onset) - onset
    return [(start + shift, end + shift), (start, end)]


def plan_recession(
    passes: list[Pass],
    onset: datetime,
    end: datetime,
    baseline_count: int,
    compare_year: int,
    min_coverage: float = 0.5,
) -> list[OrbitPlan]:
    """One plan per post-event pass (not only the first) up to `end`, with the same pre-event baseline and the
    same comparison-year bracketing as plan_orbits. Added for the recession series; the detection rules are unchanged."""
    plans = []
    for orbit in sorted({p.orbit for p in passes}):
        own = [p for p in passes if p.orbit == orbit and p.coverage >= min_coverage]
        after = [p for p in own if onset < p.time < end]
        if not after:
            continue
        baseline = preceding(own, onset, baseline_count)
        in_year = [p for p in own if p.time.year == compare_year]
        for post in after:
            compare = [
                PairPlan(post=c, baseline=preceding(own, c.time, baseline_count))
                for c in bracketing(in_year, same_date_in(compare_year, post.time))
            ]
            plans.append(
                OrbitPlan(
                    orbit=orbit,
                    direction=post.direction,
                    event=PairPlan(post=post, baseline=baseline),
                    hours_after_onset=round((post.time - onset).total_seconds() / 3600, 1),
                    mapped=True,
                    compare=compare,
                )
            )
    return sorted(plans, key=lambda p: p.event.post.time)
