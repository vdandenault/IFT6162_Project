"""Native PI equations and PCHIP planning approximation.

Source: https://github.com/ksemmendinger/loslr_regulation_optimization
Path: objectiveFunctions/legacyPIs/
Native scoring is unchanged.
"""

import json
from functools import lru_cache
from pathlib import Path

import jax.numpy as jnp
import numpy as np
import pandas as pd
from scipy.interpolate import PchipInterpolator

PI_WEIGHTS = np.array([1.015735e-03, 1.627207e-02, 2.250492e-08, 5.480629e-06])
OBJECTIVES = (
    "upstream_coastal",
    "downstream_coastal",
    "negative_energy_value",
    "recreational_boating",
)

data = json.loads(Path(__file__).with_name("pi_data.json").read_text())
UPSTREAM = tuple(map(tuple, data["UPSTREAM"]))
DOWNSTREAM = tuple(map(tuple, data["DOWNSTREAM"]))
BOATING = tuple(map(tuple, data["BOATING"]))
OPG_PRICE = tuple(data["OPG_PRICE"])
NYPA_PRICE = tuple(data["NYPA_PRICE"])
NIAGARA_BASIN = tuple(data["NIAGARA_BASIN"])
SCENIC_FLOW = tuple(data["SCENIC_FLOW"])


def fit_pchip(levels, costs):
    """Fit shape-preserving cubics on normalized water levels."""
    x = np.asarray(levels, dtype=np.float64)
    y = np.asarray(costs, dtype=np.float64)
    order = np.argsort(x, kind="stable")
    x, y = x[order], y[..., order]
    origin, width = x[0], x[-1] - x[0]
    z = (x - origin) / width
    spline = PchipInterpolator(z, y, axis=-1)
    coeff = np.moveaxis(spline.c, (0, 1), (-1, -2))
    return np.asarray(origin), np.asarray(width), z, coeff


@lru_cache(maxsize=4)
def load_pi_tables(native_root):
    """Load and interpolate native lookup tables once per root."""
    root = Path(native_root) / "objectiveFunctions/legacyPIs/data"
    tables = {}

    for key, name in UPSTREAM + DOWNSTREAM:
        df = pd.read_csv(root / f"coastal{name}StaticImpacts.csv")
        tables["coastal_" + key] = fit_pchip(df["waterLevel"], df["buildingsImpacted"])

    static = pd.read_csv(root / "coastalOntarioStaticImpacts.csv")
    dynamic = pd.read_csv(root / "coastalOntarioDynamicImpacts.csv")
    lookup = {}
    for key, value in zip(dynamic["matchString"], dynamic["buildingsImpacted"]):
        lookup.setdefault(str(key), float(value))
    levels = static["waterLevel"].to_numpy()
    monthly = np.array(
        [[lookup[f"{str(h).rstrip('.0')}_{month}"] for h in levels] for month in range(1, 13)]
    )
    tables["dynamic_ontLevel"] = fit_pchip(levels, monthly)

    for key, name in BOATING:
        df = pd.read_csv(root / f"rb{name}Impacts.csv")
        monthly = np.stack(
            [
                df[str(month)].to_numpy(dtype=np.float64)
                if 4 <= month <= 11
                else np.zeros(len(df), dtype=np.float64)
                for month in range(1, 13)
            ]
        )
        tables["boating_" + key] = fit_pchip(df["waterLevel"], monthly)
    return tables


def interpolate(level, table, month=None):
    """Evaluate the local cubic polynomial using JAX."""
    origin, width, breaks, coeff = map(jnp.asarray, table)
    if month is not None:
        coeff = coeff[month - 1]
    z = jnp.clip((level - origin) / width, 0.0, 1.0)
    i = jnp.clip(jnp.searchsorted(breaks, z, side="right") - 1, 0, len(breaks) - 2)
    a, b, c, d = coeff[i]
    t = z - breaks[i]
    return ((a * t + b) * t + c) * t + d


def upstream_coastal(levels, month, tables):
    static = sum(interpolate(levels[k], tables["coastal_" + k]) for k, _ in UPSTREAM)
    return static + interpolate(levels["ontLevel"], tables["dynamic_ontLevel"], month)


def downstream_coastal(levels, tables):
    return sum(interpolate(levels[k], tables["coastal_" + k]) for k, _ in DOWNSTREAM)


def recreational_boating(levels, qm, month, tables):
    total = sum(interpolate(levels[k], tables["boating_" + k], month) for k, _ in BOATING)
    return jnp.where((qm >= 15) & (qm <= 42), total, 0.0)


def hydropower(qm, q, erie_out, h, headwater, tailwater):
    """Original energy-value equations in JAX; q in native flow units."""
    dtype = jnp.result_type(q, h)
    opg_price = jnp.asarray(OPG_PRICE, dtype=dtype)[qm - 1]
    nypa_price = jnp.asarray(NYPA_PRICE, dtype=dtype)[qm - 1]
    basin = jnp.asarray(NIAGARA_BASIN, dtype=dtype)[qm - 1]
    scenic = jnp.asarray(SCENIC_FLOW, dtype=dtype)[qm - 1]
    units = 16.0
    hours = 24.0 * 7.609
    flow = q * 10.0 / 2.0
    head = jnp.where(headwater - tailwater < 15.0, 0.0, headwater - tailwater)

    b = jnp.minimum(head, 26.9723842267373)
    best_flow = -0.200768589170985 * b**2 + 11.2212829453861 * b + 137.103100753584
    best_eff = -0.0000507474686395653 * b**2 + 0.0114091120517272 * b - 0.0358835196134448
    m = jnp.minimum(head, 25.8632227463708)
    max_flow = 0.0349958407611678 * m**2 + 1.81520817689294 * m + 248.145236417559
    max_eff = 0.0000476160776591079 * m**2 + 0.00547943539251766 * m + 0.0430730607896427
    class1, class2 = units * best_flow, units * max_flow
    # Protect the inactive interpolation branch at a degenerate capacity.
    denom = units * (max_flow - best_flow)
    denom = jnp.where(denom == 0, 1.0, denom)
    opg_mid = flow * (best_eff + (max_eff - best_eff) * (flow - class1) / denom)
    opg = jnp.where(
        flow < class1, best_eff * flow, jnp.where(flow > class2, max_eff * class2, opg_mid)
    )

    nypa_max = 73.3668 + 15.6074 * head - 0.235229 * head**2
    per_unit = flow / units
    nypa_low = 0.00981 * flow * head * (0.7231 + 0.0141374 * head - 0.000269745 * head**2)
    nypa_high = units * (-29.4562 + 4.10228 * head - 0.014773 * head**2)
    nypa_mid = 0.00981 * flow * head * (
        0.723104 + 0.0141374 * head - 0.000269745 * head**2
    ) + units * (
        -30.6239
        - 1.04109 * head
        + (0.380326 + 0.00415784 * head) * per_unit
        - 0.00103134 * per_unit**2
    )
    nypa = jnp.where(
        per_unit <= 250.0, nypa_low, jnp.where(per_unit > nypa_max, nypa_high, nypa_mid)
    )

    # Niagara River (same native seasonal flows and price schedules).
    nf = erie_out - basin - 195.39
    ft = 0.3048
    opg_share = 0.5 * (nf - scenic - 1900 * ft**3)
    nypa_share = 0.5 * (nf - scenic + 1900 * ft**3)
    p = nf / (1000 * ft**3) - 140
    t1 = 246.0663 + 0.0245372 * p + 0.0000845267 * p**2 + 0.000000209902 * p**3
    t2 = 247.7059 + 0.021292 * p + 0.0000855841 * p**2 + 0.00000021885 * p**3
    beck_tw = ft * (t1 + (t2 - t1) * ((h / ft - 244) / 2))
    opg_niagara = (
        jnp.minimum(opg_share, 2270) * (23 / ft**3) / 1000 * ((538 * ft) - beck_tw) / (290.9 * ft)
    )
    moses_tw = ft * (65.7001 + 0.000050985 * (nf * 35.3147) + 0.712332 * (h / ft))
    n = jnp.minimum(nypa_share, 2860) * 35.3147
    nypa_niagara = (
        n * 62.4 * ((561.5 - (n / 1000) ** 2 / 420) - moses_tw / ft) * 0.92 * 1.356 * 1e-6
    )
    peaking = jnp.clip(1.0 - (q - 708.0) / (793.0 - 708.0), 0.0, 1.0) * 7.609 * 50000
    return hours * ((opg + opg_niagara) * opg_price + (nypa + nypa_niagara) * nypa_price) + peaking


def stage_indicators(h, q, qm, erie_out, routing, tables):
    levels = {**routing, "ontLevel": h}
    month = (qm - 1) // 4 + 1
    return jnp.stack(
        (
            upstream_coastal(levels, month, tables),
            downstream_coastal(levels, tables),
            -hydropower(qm, q, erie_out, h, levels["saundershwLevel"], levels["saunderstwLevel"]),
            recreational_boating(levels, qm, month, tables),
        )
    )
