"""Boundary-limited Manhattan planning over online tile classifications."""

from __future__ import annotations

DIRECTIONS = ((0, 1), (1, 0), (0, -1), (-1, 0))
NAMES = {(0, 1): "+Y", (1, 0): "+X", (0, -1): "-Y", (-1, 0): "-X"}
DEFAULT_BLANK_RULE = "cross_check"


def _distance(a, b):
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


def manhattan_scan(domain, seed, events, rule=DEFAULT_BLANK_RULE):
    """Yield the next XY grid point and accept its freshly observed status.

    Close a leg using the selected blank rule. From useful tiles, queue
    perpendicular probes. When a leg closes, reverse or turn to the nearest
    pending frontier. Each remaining frontier can still be explored.
    """
    if rule not in {"single_blank", "two_blank", "cross_check"}:
        raise ValueError(f"Unknown Manhattan blank rule {rule!r}")
    observations = {}
    frontier = set()
    last = seed
    heading = None

    def observe(point):
        nonlocal last
        status = yield point
        if status not in {"sample", "blank", "uncertain"}:
            raise ValueError(f"Invalid adaptive observation {status!r}")
        observations[point] = status
        last = point
        if status != "blank":
            frontier.update((point, d) for d in DIRECTIONS)

    def priority(leg):
        point, delta = leg
        adjacent = (point[0] + delta[0], point[1] + delta[1])
        turn = (
            heading is not None and delta[0] * heading[0] + delta[1] * heading[1] == 0
        )
        return (
            adjacent in observations,
            _distance(last, adjacent),
            not turn,
            DIRECTIONS.index(delta),
            point,
        )

    bootstrap = sorted(domain, key=lambda point: (_distance(seed, point), point))
    for point in bootstrap:
        if _distance(seed, point) > 2:
            break
        yield from observe(point)
        if frontier:
            break
    if not frontier:
        events.append(dict(reason="seed_not_found", grid=list(last)))
        return

    attempted = set()
    while frontier:
        start, delta = min(frontier, key=priority)
        frontier.remove((start, delta))
        if (start, delta) in attempted:
            continue
        blank_streak = 0
        point = start
        captured = []
        while True:
            attempted.add((point, delta))
            point = point[0] + delta[0], point[1] + delta[1]
            if point not in domain:
                reason = "envelope"
                break
            if point not in observations:
                yield from observe(point)
                captured.append(list(point))
            blank_streak = blank_streak + 1 if observations[point] == "blank" else 0
            adjacent_blank = any(
                observations.get(
                    (point[0] + sign * delta[1], point[1] + sign * delta[0])
                )
                == "blank"
                for sign in (-1, 1)
            )
            early_stop = rule == "single_blank" or (
                rule == "cross_check" and adjacent_blank
            )
            if blank_streak >= 2 or (blank_streak == 1 and early_stop):
                reason = "confirmed_blank"
                break
        if captured:
            if heading is None:
                action = "start"
            elif delta == heading:
                action = "continue"
            elif delta == (-heading[0], -heading[1]):
                action = "reverse"
            else:
                action = "turn"
            events.append(
                dict(
                    action=action,
                    direction=NAMES[delta],
                    reason=reason,
                    grid=list(point),
                    acquired=captured,
                )
            )
            heading = delta
