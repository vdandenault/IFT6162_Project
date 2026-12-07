"""Differentiable St. Lawrence River hydraulic routing.

Adapted from the LOSLR Plan 2014 routing model. Original hydraulic
equations and coefficients are preserved, with engineering rounding
removed to enable automatic differentiation.

Reference:
https://github.com/ksemmendinger/loslr_regulation_optimization
Source: functions/routing/stlaw.py::stLawrenceRouting
"""

import jax.numpy as jnp

ROUTING_KEYS = (
    "ogdensburgR",
    "cardinalR",
    "iroquoishwR",
    "saundershwR",
    "iroquoistwR",
    "morrisburgR",
    "longsaultR",
    "saunderstwR",
    "cornwallR",
    "summerstownR",
    "ptclaireR",
    "batiscanR",
    "threeriversR",
    "stpierreR",
    "sorelR",
    "varennesR",
    "desprairiesOut",
    "richelieuOut",
    "stfrancoisOut",
    "stmauriceOut",
    "tidalInd",
)


def st_lawrence_routing(h, q, x):
    """Return all 24 native routing outputs without engineering rounding."""
    king = h - 0.03
    d = king - 62.40
    q_cms = q * 10.0
    stlouis = q + x["slonFlow"] / 10.0
    sl = stlouis * 10.0

    def upstream(r, a, b, c, flow=q):
        return king - x[r] * (flow / (a * d**b)) ** (1.0 / c)

    og = upstream("ogdensburgR", 6.328, 2.0925, 0.4103)
    alex = king - 0.39 * (king - og)
    brock = king - 0.815 * (king - og)
    card = upstream("cardinalR", 1.94908, 2.3981, 0.4169)
    ih = upstream("iroquoishwR", 2.36495, 2.2886, 0.4158)
    sh_raw = upstream("saundershwR", 21.603, 2.2586, 0.3749, q_cms)
    controlled = ((sh_raw) > 73.87) & (x["iceInd"] != 2)
    sh = jnp.where(controlled, 73.783, sh_raw)
    it = jnp.where(
        controlled,
        73.78 + q_cms**1.841 / (73.78 - 55) ** 5.891,
        upstream("iroquoistwR", 2.42291, 2.2721, 0.4118),
    )
    morris = jnp.where(
        controlled,
        73.78 + 6.799 * q_cms**1.913 / 811896440.84868,
        upstream("morrisburgR", 2.39537, 2.245, 0.3999),
    )
    ls = jnp.where(
        controlled,
        73.78 + 1408000 * q_cms**2.188 / 12501578154791700,
        upstream("longsaultR", 2.29896, 2.2381, 0.3870),
    )
    st = 44.50 + 0.006338 * (x["saunderstwR"] * q_cms) ** 0.7158
    cornwall = 45.00 + 0.0756 * (x["cornwallR"] * q_cms) ** 0.364
    summerstown = 46.10 + 0.0109 * (x["summerstownR"] * q_cms) ** 0.451
    pc = 16.57 + (x["ptclaireR"] * sl / 604.0) ** 0.58

    def downstream(r, a, b, c, e, exponent, tide, rich=0.0):
        f = (
            a * sl
            + b * x["desprairiesOut"]
            + c * x["stfrancoisOut"]
            + e * x["stmauriceOut"]
            + rich * x["richelieuOut"]
        )
        return (f * x[r]) ** exponent + tide * x["tidalInd"]

    # Native input extraction deliberately uses varennesR for Jetty 1.
    jetty = downstream("varennesR", 0.001757, 0.000684, 0.001161, 0.000483, 0.6587, 0.9392)
    lambert = pc * 1.583 - 27.471
    varennes = downstream("varennesR", 0.001438, 0.001377, 0.001442, 0.000698, 0.6373, 1.0578)
    sorel = downstream("sorelR", 0.001075, 0.001126, 0.001854, 0.000882, 0.6331, 1.277)
    pierre = downstream("stpierreR", 0.000807, 0.001199, 0.001954, 0.000976, 0.6529, 1.4772)
    trois = downstream(
        "threeriversR", 0.000584, 0.000690, 0.001197, 0.000787, 0.7042, 1.5895, 0.000957
    )
    batiscan = downstream(
        "batiscanR", 0.000422, 0.000553, 0.001023, 0.000682, 0.6941, 1.8303, 0.000903
    )
    return {
        "stlouisFlow": stlouis,
        "kingstonLevel": king,
        "alexbayLevel": alex,
        "brockvilleLevel": brock,
        "ogdensburgLevel": og,
        "cardinalLevel": card,
        "iroquoishwLevel": ih,
        "iroquoistwLevel": it,
        "morrisburgLevel": morris,
        "longsaultLevel": ls,
        "saundershwLevel": sh,
        "saunderstwLevel": st,
        "cornwallLevel": cornwall,
        "summerstownLevel": summerstown,
        "lerybeauharnoisLevel": pc,
        "ptclaireLevel": pc,
        "jetty1Level": jetty,
        "stlambertLevel": lambert,
        "varennesLevel": varennes,
        "sorelLevel": sorel,
        "lacstpierreLevel": pierre,
        "maskinongeLevel": pierre,
        "troisrivieresLevel": trois,
        "batiscanLevel": batiscan,
    }
