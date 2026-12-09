import numpy as np

from reservoir_control.systems.loslr.causal import CausalOntarioSession
from reservoir_control.systems.loslr.model import Plan2014
from reservoir_control.utils import COUPLED_CONFIG, load_settings

CONFIG = COUPLED_CONFIG


def load_protocol(path=CONFIG):
    c = load_settings(path, "protocol")
    numeric = [v for v in c.values() if isinstance(v, (int, float))]
    if c["schema_version"] != 1 or not np.isfinite(numeric).all():
        raise ValueError("Supported finite study settings required")
    if c["horizon"] != 4 or c["downstream_mode"] != "plan2014_f_tiers":
        raise ValueError("This adapter implements four-period F-tier planning")
    if (
        not 0 < c["controlled_fraction"] < 1
        or c["ottawa_capacity_m3"] <= 0
        or not 0 < c["ottawa_initial_fraction"] < 1
        or c["ottawa_max_release_m3_s"] <= 0
        or c["routing_lag_periods"] != 0
        or c["routing_gain"] != 1
    ):
        raise ValueError(
            "Valid aggregate settings and explicit zero-lag unit-gain routing required"
        )
    for key in (
        "flood_weight",
        "low_water_weight",
        "release_change_weight",
        "terminal_weight",
        "follower_service_weight",
        "follower_storage_weight",
        "follower_flood_weight",
        "follower_terminal_weight",
    ):
        if c[key] < 0:
            raise ValueError("Nonnegative objective weights required")
    train = set(range(c["training_years"][0], c["training_years"][1] + 1))
    dev = set(range(c["development_years"][0], c["development_years"][1] + 1)) | set(
        c["development_events"]
    )
    test = set(c["reserved_test_years"])
    if train & dev or train & test or dev & test:
        raise ValueError("Training, development and test membership must be disjoint")
    if not set(c["pilot_years"]) <= dev:
        raise ValueError("Pilot cases must belong to development")
    return c


def f_limit_target(ontario_beginning_m):
    """Plan 2014 Annex B, Table B4; metre IGLD 1985 targets."""
    x = float(ontario_beginning_m)
    if not np.isfinite(x):
        raise ValueError("Finite beginning level required")
    return (
        22.10
        if x < 75.30
        else 22.20
        if x < 75.37
        else 22.33
        if x < 75.50
        else 22.40
        if x < 75.60
        else 22.48
    )


def operating_cost(
    start_level, end_level, downstream, release, previous_release, c, terminal=False
):
    upstream = max(0.0, end_level - c["ontario_flood_cap_m"])
    down = max(0.0, downstream - f_limit_target(start_level))
    low = max(0.0, c["ontario_low_water_m"] - end_level)
    components = dict(
        flood_cost=c["flood_weight"] * upstream**2
        + c.get("pointe_claire_flood_weight", c["flood_weight"]) * down**2,
        low_water_cost=c["low_water_weight"] * low**2,
        release_change_cost=c["release_change_weight"] * ((release - previous_release) / 1000) ** 2,
        terminal_cost=c["terminal_weight"] * (end_level - c["terminal_target_m"]) ** 2
        if terminal
        else 0.0,
    )
    return sum(components.values()), components


def start_states(model, frame, years):
    """Cache common annual Ontario starts using causal rule-curve warmup only."""
    session = CausalOntarioSession(model, frame)
    rule = Plan2014(model.reference)
    wanted, found = set(years), {}
    while not session.done:
        decision, time = session.information()
        if time.year in wanted and time.period == 1:
            found[time.year] = (session.state, session.index)
            if len(found) == len(wanted):
                break
        session.step(rule.action(session.state, decision.forecast, time))
    if set(found) != wanted:
        raise ValueError("Requested complete years are unavailable")
    return found
