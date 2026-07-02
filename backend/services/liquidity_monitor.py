"""FRED liquidity & plumbing monitor for the daily news layer.

Three legs of system liquidity, refreshed each /news run from free FRED data
(fredgraph.csv, no API key):

- plumbing   : SOFR-IORB / SOFR-EFFR spreads (reserve scarcity, repo pressure)
- conditions : NFCI / ANFCI (broad financial conditions vs history)
- quantity   : net liquidity = Fed balance sheet - TGA - RRP, plus reserves

Stdlib only and fully fail-soft: any fetch/parse error degrades or errors the
payload but never raises, so it cannot kill the news run.
"""

from __future__ import annotations

import urllib.request
from collections.abc import Callable
from datetime import date, datetime, timedelta, timezone

FRED_CSV_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv"
FRED_TIMEOUT_SECONDS = 10

# FRED series ids. Units (verified live 2026-06-29):
#   WALCL / WTREGEN / WRESBAL -> MILLIONS of USD
#   RRPONTSYD                 -> BILLIONS of USD   <- must convert before net-liq math
#   SOFR / IORB / EFFR        -> percent
#   NFCI / ANFCI              -> standardized index (0 = historical average)
SERIES: tuple[str, ...] = (
    "SOFR",
    "IORB",
    "EFFR",
    "NFCI",
    "ANFCI",
    "WALCL",
    "WTREGEN",
    "RRPONTSYD",
    "WRESBAL",
)

THRESHOLDS: dict[str, float] = {
    "plumbing_watch_bps": 0.0,
    "plumbing_alert_bps": 5.0,
    "anfci_watch": 0.0,
    "anfci_alert": 0.5,
    "net_liq_draining_watch_bn": -150.0,
    "net_liq_draining_alert_bn": -400.0,
    "rrp_low_watch_bn": 100.0,
    "rrp_low_alert_bn": 25.0,
}

QUANTITY_ASOF_MAX_LAG_DAYS: dict[str, int] = {
    "WALCL": 10,
    "WTREGEN": 10,
    "RRPONTSYD": 5,
}

THRESHOLD_EPSILON_BPS = 1e-9

Observation = tuple[date, float]


def parse_fred_csv(text: str, series_id: str) -> list[Observation]:
    """Parse a fredgraph.csv body into sorted (date, value) rows.

    Skips the header and FRED NA markers (empty or "."), tolerates stray
    lines, and returns rows sorted ascending by date.
    """
    rows: list[Observation] = []
    for line in text.strip().splitlines()[1:]:
        parts = line.split(",")
        if len(parts) < 2:
            continue
        date_str, value_str = parts[0].strip(), parts[1].strip()
        if not date_str or value_str in ("", "."):
            continue
        try:
            observed = date.fromisoformat(date_str)
            value = float(value_str)
        except ValueError:
            continue
        rows.append((observed, value))
    rows.sort(key=lambda row: row[0])
    return rows


def net_liquidity_mm(*, walcl_mm: float, tga_mm: float, rrp_bn: float) -> float:
    """Net liquidity in MILLIONS: Fed balance sheet - TGA - RRP.

    RRP is reported in billions; convert to millions before subtracting.
    """
    return walcl_mm - tga_mm - rrp_bn * 1000.0


def build_liquidity_monitor(
    *,
    fetch_csv: Callable[[str], str] | None = None,
    now: datetime | None = None,
) -> dict[str, object]:
    reference = now or datetime.now(timezone.utc)
    fetcher = fetch_csv or (lambda series_id: _fetch_fred(series_id, now=reference))

    series: dict[str, list[Observation]] = {}
    errors: list[dict[str, str]] = []
    for series_id in SERIES:
        try:
            rows = parse_fred_csv(fetcher(series_id), series_id)
            if not rows:
                raise ValueError("no observations returned")
            series[series_id] = rows
        except Exception as exc:  # fetch/parse failure must not kill the news run
            errors.append({"source": series_id, "message": str(exc)})
            series[series_id] = []

    legs: dict[str, object] = {}
    plumbing = _build_plumbing(series)
    if plumbing is not None:
        legs["plumbing"] = plumbing
    conditions = _build_conditions(series)
    if conditions is not None:
        legs["conditions"] = conditions
    quantity, quantity_errors = _build_quantity(series)
    errors.extend(quantity_errors)
    if quantity is not None:
        legs["quantity"] = quantity

    if not legs:
        return {
            "status": "error",
            "overall_level": "unknown",
            "as_of": None,
            "legs": {},
            "signals": [],
            "errors": errors,
        }

    signals = _classify_signals(legs)
    as_of = None
    if isinstance(quantity, dict):
        as_of = quantity.get("as_of")
    if as_of is None and isinstance(plumbing, dict):
        as_of = plumbing.get("as_of")
    return {
        "status": "ok" if not errors else "degraded",
        "overall_level": _overall_level(signals),
        "as_of": as_of,
        "legs": legs,
        "signals": signals,
        "errors": errors,
    }


def _build_plumbing(series: dict[str, list[Observation]]) -> dict[str, object] | None:
    sofr = _latest(series.get("SOFR"))
    iorb = _latest(series.get("IORB"))
    effr = _latest(series.get("EFFR"))
    if sofr is None and iorb is None and effr is None:
        return None

    leg: dict[str, object] = {}
    if sofr is not None:
        leg["sofr"] = round(sofr[1], 4)
        leg["as_of"] = sofr[0].isoformat()
    if iorb is not None:
        leg["iorb"] = round(iorb[1], 4)
    if effr is not None:
        leg["effr"] = round(effr[1], 4)

    if sofr is not None and iorb is not None:
        raw_bps = _spread_bps_raw(series, "SOFR", "IORB", sofr[0])
        leg["sofr_iorb_bps_raw"] = raw_bps
        leg["sofr_iorb_bps"] = _round_or_none(raw_bps, 1)
        leg["sofr_iorb_bps_1m"] = _spread_bps(series, "SOFR", "IORB", sofr[0] - timedelta(days=30))
        leg["sofr_iorb_bps_3m"] = _spread_bps(series, "SOFR", "IORB", sofr[0] - timedelta(days=90))
    if sofr is not None and effr is not None:
        leg["sofr_effr_bps"] = _spread_bps(series, "SOFR", "EFFR", sofr[0])
    return leg


def _build_conditions(series: dict[str, list[Observation]]) -> dict[str, object] | None:
    nfci = _latest(series.get("NFCI"))
    anfci = _latest(series.get("ANFCI"))
    if nfci is None and anfci is None:
        return None

    leg: dict[str, object] = {}
    if nfci is not None:
        leg["nfci"] = round(nfci[1], 3)
        leg["nfci_1m"] = _round_or_none(_asof(series.get("NFCI"), nfci[0] - timedelta(days=30)), 3)
        leg["as_of"] = nfci[0].isoformat()
    if anfci is not None:
        leg["anfci"] = round(anfci[1], 3)
        leg["anfci_1m"] = _round_or_none(_asof(series.get("ANFCI"), anfci[0] - timedelta(days=30)), 3)
        leg.setdefault("as_of", anfci[0].isoformat())
    return leg


def _build_quantity(series: dict[str, list[Observation]]) -> tuple[dict[str, object] | None, list[dict[str, str]]]:
    walcl = _latest(series.get("WALCL"))
    tga = _latest(series.get("WTREGEN"))
    rrp = _latest(series.get("RRPONTSYD"))
    reserves = _latest(series.get("WRESBAL"))
    if walcl is None and tga is None and rrp is None and reserves is None:
        return None, []

    leg: dict[str, object] = {}
    errors: list[dict[str, str]] = []
    if walcl is not None:
        leg["walcl_tn"] = round(walcl[1] / 1_000_000.0, 3)
        leg["as_of"] = walcl[0].isoformat()
    if reserves is not None:
        leg["reserves_tn"] = round(reserves[1] / 1_000_000.0, 3)
    if rrp is not None:
        leg["rrp_bn"] = round(rrp[1], 1)
    if tga is not None:
        leg["tga_bn"] = round(tga[1] / 1000.0, 1)

    anchor = walcl[0] if walcl is not None else None
    if anchor is not None:
        latest_mm, latest_issues = _net_liq_at(series, anchor)
        errors.extend(_quantity_errors(anchor, latest_issues))
        if latest_mm is not None:
            leg["net_liq_tn"] = round(latest_mm / 1_000_000.0, 3)
            prior_1m, issues_1m = _net_liq_at(series, anchor - timedelta(days=30))
            errors.extend(_quantity_errors(anchor - timedelta(days=30), issues_1m))
            leg["net_liq_1m_tn"] = _scaled_or_none(
                prior_1m, 1_000_000.0, 3
            )
            prior_3m, issues_3m = _net_liq_at(series, anchor - timedelta(days=90))
            errors.extend(_quantity_errors(anchor - timedelta(days=90), issues_3m))
            leg["net_liq_3m_tn"] = _scaled_or_none(
                prior_3m, 1_000_000.0, 3
            )
            prior_4w, issues_4w = _net_liq_at(series, anchor - timedelta(days=28))
            errors.extend(_quantity_errors(anchor - timedelta(days=28), issues_4w))
            if prior_4w is not None:
                leg["net_liq_chg_4w_bn"] = round((latest_mm - prior_4w) / 1000.0, 1)
    return leg, errors


def _net_liq_at(series: dict[str, list[Observation]], when: date) -> tuple[float | None, list[str]]:
    walcl, walcl_issue = _fresh_asof_value(series, "WALCL", when)
    tga, tga_issue = _fresh_asof_value(series, "WTREGEN", when)
    rrp, rrp_issue = _fresh_asof_value(series, "RRPONTSYD", when)
    issues = [issue for issue in (walcl_issue, tga_issue, rrp_issue) if issue is not None]
    if issues or walcl is None or tga is None or rrp is None:
        return None, issues
    return net_liquidity_mm(walcl_mm=walcl, tga_mm=tga, rrp_bn=rrp), []


def _fresh_asof_value(
    series: dict[str, list[Observation]],
    series_id: str,
    when: date,
) -> tuple[float | None, str | None]:
    observed = _asof_observation(series.get(series_id), when)
    if observed is None:
        return None, f"{series_id} has no observation on or before {when.isoformat()}"
    max_lag = QUANTITY_ASOF_MAX_LAG_DAYS[series_id]
    lag_days = (when - observed[0]).days
    if lag_days > max_lag:
        return (
            None,
            f"{series_id} latest <= {when.isoformat()} is {observed[0].isoformat()} "
            f"({lag_days}d old; max {max_lag}d)",
        )
    return observed[1], None


def _quantity_errors(when: date, issues: list[str]) -> list[dict[str, str]]:
    if not issues:
        return []
    return [{
        "source": "quantity",
        "message": f"net liquidity unavailable at {when.isoformat()}: {'; '.join(issues)}",
    }]


def _spread_bps(
    series: dict[str, list[Observation]],
    left: str,
    right: str,
    when: date,
) -> float | None:
    return _round_or_none(_spread_bps_raw(series, left, right, when), 1)


def _spread_bps_raw(
    series: dict[str, list[Observation]],
    left: str,
    right: str,
    when: date,
) -> float | None:
    left_value = _asof(series.get(left), when)
    right_value = _asof(series.get(right), when)
    if left_value is None or right_value is None:
        return None
    return (left_value - right_value) * 100.0


def _classify_signals(legs: dict[str, object]) -> list[dict[str, str]]:
    signals: list[dict[str, str]] = []
    plumbing = legs.get("plumbing") if isinstance(legs.get("plumbing"), dict) else {}
    conditions = legs.get("conditions") if isinstance(legs.get("conditions"), dict) else {}
    quantity = legs.get("quantity") if isinstance(legs.get("quantity"), dict) else {}

    bps = plumbing.get("sofr_iorb_bps_raw")  # type: ignore[union-attr]
    display_bps = plumbing.get("sofr_iorb_bps")  # type: ignore[union-attr]
    if isinstance(bps, (int, float)):
        rendered_bps = display_bps if isinstance(display_bps, (int, float)) else bps
        if _bps_gte(bps, THRESHOLDS["plumbing_alert_bps"]):
            signals.append(_signal("alert", "plumbing_pressure",
                f"SOFR is {rendered_bps:+.1f}bps vs IORB - repo funding bid up, reserves scarce."))
        elif _bps_gte(bps, THRESHOLDS["plumbing_watch_bps"]):
            signals.append(_signal("watch", "plumbing_pressure",
                f"SOFR {rendered_bps:+.1f}bps vs IORB (at/above floor) - reserves tightening from abundant."))

    anfci = conditions.get("anfci")  # type: ignore[union-attr]
    if isinstance(anfci, (int, float)):
        if anfci >= THRESHOLDS["anfci_alert"]:
            signals.append(_signal("alert", "financial_conditions_tight",
                f"ANFCI {anfci:+.3f} - conditions much tighter than the cycle implies."))
        elif anfci >= THRESHOLDS["anfci_watch"]:
            signals.append(_signal("watch", "financial_conditions_tight",
                f"ANFCI {anfci:+.3f} - conditions tighter than the cycle implies."))

    chg = quantity.get("net_liq_chg_4w_bn")  # type: ignore[union-attr]
    if isinstance(chg, (int, float)):
        if chg <= THRESHOLDS["net_liq_draining_alert_bn"]:
            signals.append(_signal("alert", "net_liquidity_draining",
                f"Net liquidity {chg:+.0f}bn over 4 weeks - sharp drain."))
        elif chg <= THRESHOLDS["net_liq_draining_watch_bn"]:
            signals.append(_signal("watch", "net_liquidity_draining",
                f"Net liquidity {chg:+.0f}bn over 4 weeks - draining at the margin."))

    rrp = quantity.get("rrp_bn")  # type: ignore[union-attr]
    if isinstance(rrp, (int, float)):
        if rrp <= THRESHOLDS["rrp_low_alert_bn"]:
            signals.append(_signal("alert", "rrp_buffer_low",
                f"RRP ${rrp:,.0f}bn - the absorber is spent; drains now hit bank reserves directly."))
        elif rrp <= THRESHOLDS["rrp_low_watch_bn"]:
            signals.append(_signal("watch", "rrp_buffer_low",
                f"RRP ${rrp:,.0f}bn - buffer nearly gone; reserves absorb the next drain."))
    return signals


def _overall_level(signals: list[dict[str, str]]) -> str:
    levels = {signal["level"] for signal in signals}
    if "alert" in levels:
        return "alert"
    if "watch" in levels:
        return "watch"
    return "calm"


def _signal(level: str, key: str, detail: str) -> dict[str, str]:
    return {"level": level, "key": key, "detail": detail}


def _bps_gte(value: float, threshold: float) -> bool:
    return value > threshold or abs(value - threshold) <= THRESHOLD_EPSILON_BPS


def _latest(rows: list[Observation] | None) -> Observation | None:
    return rows[-1] if rows else None


def _asof(rows: list[Observation] | None, when: date) -> float | None:
    observed = _asof_observation(rows, when)
    return observed[1] if observed is not None else None


def _asof_observation(rows: list[Observation] | None, when: date) -> Observation | None:
    if not rows:
        return None
    chosen: Observation | None = None
    for observed, value in rows:  # ascending
        if observed <= when:
            chosen = (observed, value)
        else:
            break
    return chosen


def _round_or_none(value: float | None, digits: int) -> float | None:
    return round(value, digits) if value is not None else None


def _scaled_or_none(value: float | None, divisor: float, digits: int) -> float | None:
    return round(value / divisor, digits) if value is not None else None


def _fetch_fred(series_id: str, *, now: datetime) -> str:
    cosd = (now.date() - timedelta(days=400)).isoformat()
    url = f"{FRED_CSV_URL}?id={series_id}&cosd={cosd}"
    # FRED's fredgraph.csv endpoint hangs on non-browser User-Agents; a browser
    # UA returns immediately (verified 2026-06-29).
    request = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(request, timeout=FRED_TIMEOUT_SECONDS) as response:
        return response.read().decode("utf-8")
