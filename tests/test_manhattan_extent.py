import pytest

from redsun_aht.plans.manhattan import manhattan_scan


def _replay(domain, seed, sample, rule):
    events = []
    plan = manhattan_scan(domain, seed, events, rule)
    point = next(plan)
    visited = []
    while True:
        visited.append(point)
        try:
            point = plan.send("sample" if point in sample else "blank")
        except StopIteration:
            return visited, events


@pytest.mark.parametrize(
    ("rule", "blank_tiles"), [("single_blank", 1), ("two_blank", 2)]
)
def test_blank_rule_closes_the_leg(rule, blank_tiles):
    visited, events = _replay({(0, i) for i in range(4)}, (0, 0), {(0, 0)}, rule)
    assert visited == [(0, i) for i in range(blank_tiles + 1)]
    assert events[-1]["reason"] == "confirmed_blank"


def test_turns_explore_both_arms_without_filling_the_opening():
    domain = {(x, y) for x in range(9) for y in range(9)}
    sample = {
        (x, y)
        for x, y in domain
        if 1 <= x <= 7 and 1 <= y <= 7 and (x in (1, 7) or y == 1)
    }
    visited, events = _replay(domain, (4, 1), sample, "single_blank")
    assert sample <= set(visited)
    assert (4, 6) not in visited
    assert any(event["action"] == "turn" for event in events)
