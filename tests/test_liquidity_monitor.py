"""Unit tests for the FRED liquidity & plumbing monitor."""

import unittest
from datetime import datetime, timezone
from unittest.mock import patch
from urllib.request import Request


def _csv(series_id: str, rows: list[tuple[str, str]]) -> str:
    body = "\n".join(f"{date},{value}" for date, value in rows)
    return f"observation_date,{series_id}\n{body}\n"


# Base dataset = current real-ish snapshot (RRP drained to ~6.4bn).
# Dates: D90=2026-03-26, D30=2026-05-25, latest near 2026-06-24/26.
_BASE = {
    "SOFR": [("2026-03-26", "3.68"), ("2026-05-25", "3.63"), ("2026-06-26", "3.62")],
    "IORB": [("2026-03-26", "3.65"), ("2026-05-25", "3.65"), ("2026-06-29", "3.65")],
    "EFFR": [("2026-03-26", "3.64"), ("2026-05-25", "3.64"), ("2026-06-26", "3.63")],
    "NFCI": [("2026-03-26", "-0.457"), ("2026-05-25", "-0.508"), ("2026-06-19", "-0.516")],
    "ANFCI": [("2026-03-26", "-0.406"), ("2026-05-25", "-0.460"), ("2026-06-19", "-0.477")],
    "WALCL": [("2026-03-26", "6657000"), ("2026-05-25", "6704000"), ("2026-06-24", "6735645")],
    "WTREGEN": [("2026-03-26", "874100"), ("2026-05-25", "830300"), ("2026-06-24", "918696")],
    "RRPONTSYD": [
        ("2026-03-26", "6.426"),
        ("2026-05-25", "6.426"),
        ("2026-06-24", "6.426"),
        ("2026-06-26", "6.426"),
    ],
    "WRESBAL": [("2026-03-26", "2994000"), ("2026-05-25", "3067000"), ("2026-06-24", "2951416")],
}


def _dataset(**overrides: list[tuple[str, str]]) -> dict[str, list[tuple[str, str]]]:
    data = {key: list(rows) for key, rows in _BASE.items()}
    data.update(overrides)
    return data


def _fetcher(data: dict[str, list[tuple[str, str]]], *, fail: set[str] | None = None):
    fail = fail or set()

    def fetch_csv(series_id: str) -> str:
        if series_id in fail:
            raise RuntimeError(f"fred unreachable: {series_id}")
        return _csv(series_id, data[series_id])

    return fetch_csv


class LiquidityParsingTest(unittest.TestCase):
    def test_parse_fred_csv_skips_na_rows_and_parses_floats(self) -> None:
        from backend.services.liquidity_monitor import parse_fred_csv

        text = "observation_date,SOFR\n2026-06-24,3.61\n2026-06-25,.\n2026-06-26,3.62\n"
        rows = parse_fred_csv(text, "SOFR")

        self.assertEqual(len(rows), 2)
        self.assertEqual(rows[-1][1], 3.62)
        self.assertEqual(rows[0][0].isoformat(), "2026-06-24")

    def test_fetch_fred_uses_browser_user_agent_and_short_timeout(self) -> None:
        from backend.services import liquidity_monitor

        captured: dict[str, object] = {}

        class FakeResponse:
            def __enter__(self) -> "FakeResponse":
                return self

            def __exit__(self, *_args: object) -> None:
                return None

            def read(self) -> bytes:
                return b"observation_date,SOFR\n2026-06-26,3.62\n"

        def fake_urlopen(request: Request, *, timeout: float) -> FakeResponse:
            captured["timeout"] = timeout
            captured["user_agent"] = request.get_header("User-agent")
            return FakeResponse()

        with patch.object(liquidity_monitor.urllib.request, "urlopen", fake_urlopen):
            text = liquidity_monitor._fetch_fred(
                "SOFR",
                now=datetime(2026, 6, 29, tzinfo=timezone.utc),
            )

        self.assertIn("2026-06-26,3.62", text)
        self.assertEqual(captured["user_agent"], "Mozilla/5.0")
        self.assertEqual(captured["timeout"], 10)

    def test_net_liquidity_converts_rrp_billions_to_millions(self) -> None:
        # THE unit gotcha: WALCL/TGA millions, RRP billions -> *1000 before subtract.
        from backend.services.liquidity_monitor import net_liquidity_mm

        value = net_liquidity_mm(walcl_mm=6_735_645.0, tga_mm=918_696.0, rrp_bn=6.426)

        self.assertEqual(value, 5_810_523.0)


class LiquidityBuildTest(unittest.TestCase):
    def test_build_computes_three_legs(self) -> None:
        from backend.services.liquidity_monitor import build_liquidity_monitor

        result = build_liquidity_monitor(fetch_csv=_fetcher(_dataset()))

        self.assertEqual(result["status"], "ok")
        plumbing = result["legs"]["plumbing"]
        self.assertEqual(plumbing["sofr_iorb_bps"], -3.0)
        self.assertEqual(plumbing["sofr_effr_bps"], -1.0)
        self.assertEqual(result["legs"]["conditions"]["anfci"], -0.477)
        self.assertAlmostEqual(result["legs"]["quantity"]["net_liq_tn"], 5.811, places=3)

    def test_calm_when_loose_and_buffer_intact(self) -> None:
        from backend.services.liquidity_monitor import build_liquidity_monitor

        # RRP high -> buffer intact; everything else loose.
        data = _dataset(
            RRPONTSYD=[
                ("2026-03-26", "300"),
                ("2026-05-25", "300"),
                ("2026-06-24", "300"),
                ("2026-06-26", "300"),
            ]
        )
        result = build_liquidity_monitor(fetch_csv=_fetcher(data))

        self.assertEqual(result["status"], "ok")
        self.assertEqual(result["overall_level"], "calm")
        self.assertEqual(result["signals"], [])

    def test_rrp_buffer_low_fires_alert(self) -> None:
        from backend.services.liquidity_monitor import build_liquidity_monitor

        result = build_liquidity_monitor(fetch_csv=_fetcher(_dataset()))

        keys = {sig["key"]: sig["level"] for sig in result["signals"]}
        self.assertEqual(keys.get("rrp_buffer_low"), "alert")
        self.assertEqual(result["overall_level"], "alert")

    def test_plumbing_pressure_alert_when_sofr_above_iorb(self) -> None:
        from backend.services.liquidity_monitor import build_liquidity_monitor

        data = _dataset(
            SOFR=[("2026-03-26", "3.60"), ("2026-05-25", "3.62"), ("2026-06-26", "3.72")],
            RRPONTSYD=[
                ("2026-03-26", "300"),
                ("2026-05-25", "300"),
                ("2026-06-24", "300"),
                ("2026-06-26", "300"),
            ],
        )
        result = build_liquidity_monitor(fetch_csv=_fetcher(data))

        keys = {sig["key"]: sig["level"] for sig in result["signals"]}
        self.assertEqual(keys.get("plumbing_pressure"), "alert")
        self.assertEqual(result["legs"]["plumbing"]["sofr_iorb_bps"], 7.0)

    def test_tiny_negative_sofr_iorb_does_not_round_into_watch(self) -> None:
        from backend.services.liquidity_monitor import build_liquidity_monitor

        data = _dataset(
            SOFR=[("2026-03-26", "3.60"), ("2026-05-25", "3.62"), ("2026-06-26", "3.6496")],
            RRPONTSYD=[
                ("2026-03-26", "300"),
                ("2026-05-25", "300"),
                ("2026-06-24", "300"),
                ("2026-06-26", "300"),
            ],
        )
        result = build_liquidity_monitor(fetch_csv=_fetcher(data))

        keys = {sig["key"]: sig["level"] for sig in result["signals"]}
        self.assertNotIn("plumbing_pressure", keys)
        self.assertEqual(result["overall_level"], "calm")

    def test_just_below_alert_spread_stays_watch_after_display_rounding(self) -> None:
        from backend.services.liquidity_monitor import build_liquidity_monitor

        data = _dataset(
            SOFR=[("2026-03-26", "3.60"), ("2026-05-25", "3.62"), ("2026-06-26", "3.6996")],
            RRPONTSYD=[
                ("2026-03-26", "300"),
                ("2026-05-25", "300"),
                ("2026-06-24", "300"),
                ("2026-06-26", "300"),
            ],
        )
        result = build_liquidity_monitor(fetch_csv=_fetcher(data))

        keys = {sig["key"]: sig["level"] for sig in result["signals"]}
        self.assertEqual(keys.get("plumbing_pressure"), "watch")
        self.assertEqual(result["legs"]["plumbing"]["sofr_iorb_bps"], 5.0)

    def test_net_liquidity_draining_watch(self) -> None:
        from backend.services.liquidity_monitor import build_liquidity_monitor

        # Drop WALCL latest hard so 4w change <= -150bn; RRP high to isolate the signal.
        data = _dataset(
            WALCL=[("2026-03-26", "6657000"), ("2026-05-25", "6704000"), ("2026-06-24", "6500000")],
            RRPONTSYD=[
                ("2026-03-26", "300"),
                ("2026-05-25", "300"),
                ("2026-06-24", "300"),
                ("2026-06-26", "300"),
            ],
        )
        result = build_liquidity_monitor(fetch_csv=_fetcher(data))

        keys = {sig["key"]: sig["level"] for sig in result["signals"]}
        self.assertEqual(keys.get("net_liquidity_draining"), "watch")

    def test_degraded_when_one_series_unavailable(self) -> None:
        from backend.services.liquidity_monitor import build_liquidity_monitor

        result = build_liquidity_monitor(fetch_csv=_fetcher(_dataset(), fail={"NFCI"}))

        self.assertEqual(result["status"], "degraded")
        # plumbing + quantity still computed
        self.assertIn("sofr_iorb_bps", result["legs"]["plumbing"])
        self.assertIn("net_liq_tn", result["legs"]["quantity"])
        sources = {err["source"] for err in result["errors"]}
        self.assertIn("NFCI", sources)

    def test_degraded_when_quantity_component_is_too_stale_for_asof_net_liq(self) -> None:
        from backend.services.liquidity_monitor import build_liquidity_monitor

        data = _dataset(
            WTREGEN=[("2026-03-26", "874100")],
            RRPONTSYD=[("2026-03-26", "300"), ("2026-05-25", "300"), ("2026-06-26", "300")],
        )
        result = build_liquidity_monitor(fetch_csv=_fetcher(data))

        self.assertEqual(result["status"], "degraded")
        quantity = result["legs"]["quantity"]
        self.assertNotIn("net_liq_tn", quantity)
        self.assertNotIn("net_liq_chg_4w_bn", quantity)
        sources = {err["source"] for err in result["errors"]}
        self.assertIn("quantity", sources)

    def test_error_when_all_series_unavailable(self) -> None:
        from backend.services.liquidity_monitor import build_liquidity_monitor

        result = build_liquidity_monitor(
            fetch_csv=_fetcher(_dataset(), fail=set(_BASE.keys()))
        )

        self.assertEqual(result["status"], "error")
        self.assertEqual(result["signals"], [])


if __name__ == "__main__":
    unittest.main()
