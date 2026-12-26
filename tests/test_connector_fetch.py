"""Tests for the connector fetch paths.

test_connectors.py covers construction, column schemas and API-key guards. The
public ``fetch`` methods and their parsing helpers sat near half covered, which
left the parts that decide whether a caller's frame is trustworthy untested:
cache reuse, per-symbol failure isolation, and how CBOE's nested JSON becomes
rows. These tests drive the HTTP session with fakes, so nothing touches network.
"""

from __future__ import annotations

import json
import threading
import traceback
from http.server import BaseHTTPRequestHandler, HTTPServer
from io import BytesIO
from unittest.mock import MagicMock, patch
from urllib.error import HTTPError

import pandas as pd
import pytest
import requests

from quantview.data.connectors.alphavantage import AlphaVantageConnector
from quantview.data.connectors.cboe import CboeConnector
from quantview.data.connectors.fred import FredConnector
from quantview.data.connectors.yahoo import YahooConnector


@pytest.fixture
def no_retry_sleep():
    """Skip the exponential backoff so failure paths run in milliseconds.

    The retry schedule waits 1, 2, 4, 8 and 60 seconds. Sleeping through it makes
    a single test take over a minute without testing anything about the retry.
    """
    with patch("quantview.data.connectors.base.time.sleep"):
        yield


def _response(payload: dict) -> MagicMock:
    resp = MagicMock()
    resp.json.return_value = payload
    resp.raise_for_status.return_value = None
    return resp


def _forbidden() -> requests.Response:
    resp = requests.Response()
    resp.status_code = 403
    return resp


def _session_returning(payload: dict) -> MagicMock:
    """A stand-in for requests.Session whose get() yields that payload."""
    session = MagicMock()
    session.get.return_value = _response(payload)
    return session


# --------------------------------------------------------------------------
# All connectors
# --------------------------------------------------------------------------


class TestConnectorUsedTwice:
    """The failed requests of one fetch must not count in the next one."""

    dates = ("2024-01-01", "2024-01-31")

    @pytest.mark.parametrize(
        ("connector", "request_method", "fetch", "arguments"),
        [
            (YahooConnector, "_fetch_single", "fetch", dates),
            (FredConnector, "_fetch_series", "fetch", dates),
            (CboeConnector, "_fetch_options_chain", "fetch", dates),
            (AlphaVantageConnector, "_make_request", "fetch", dates),
            (AlphaVantageConnector, "_make_request", "fetch_fundamentals", ()),
        ],
    )
    def test_every_fetch_counts_from_zero(
        self, monkeypatch, no_retry_sleep, connector, request_method, fetch, arguments
    ):
        monkeypatch.setattr(connector, request_method, MagicMock(side_effect=OSError("down")))
        conn = connector(cache_ttl=0)
        conn.api_key = "test-key"

        counts = []
        for _ in range(2):
            getattr(conn, fetch)(["AAPL"], *arguments)
            counts.append(conn._failures)

        assert counts[0] == counts[1] > 0

    @pytest.mark.parametrize(
        ("connector", "request_method"),
        [(CboeConnector, "_fetch_options_chain"), (AlphaVantageConnector, "_make_request")],
    )
    def test_two_failures_do_not_shorten_the_next_fetch(
        self, monkeypatch, no_retry_sleep, connector, request_method
    ):
        """Three failures in a row end a fetch. Two and two in separate ones do not."""
        request = MagicMock(side_effect=OSError("down"))
        monkeypatch.setattr(connector, request_method, request)
        conn = connector(cache_ttl=0)
        conn.api_key = "test-key"

        for symbols in (["AAPL", "MSFT"], ["SPY", "QQQ"]):
            conn.fetch(symbols, *self.dates)

        assert request.call_count == 4 * connector.MAX_RETRIES


# --------------------------------------------------------------------------
# CBOE
# --------------------------------------------------------------------------

CBOE_PAYLOAD = {
    "data": {
        "options": {
            "2024-01-19": {
                "450.0": {
                    "call": {
                        "quote": {"bid": 10.5, "ask": 11.0, "volume": 100, "open_interest": 500},
                        "greeks": {
                            "iv": 0.25,
                            "delta": 0.6,
                            "gamma": 0.02,
                            "vega": 0.15,
                            "theta": -0.05,
                            "rho": 0.03,
                        },
                    },
                    "put": {
                        "quote": {"bid": 12.0, "ask": 12.5, "volume": 80, "open_interest": 400},
                        "greeks": {"iv": 0.27, "delta": -0.4, "gamma": 0.02, "vega": 0.15},
                    },
                }
            }
        }
    }
}


class TestCboeParsing:
    def test_expands_each_strike_into_a_call_and_a_put(self):
        conn = CboeConnector()

        df = conn._parse_options_data("SPY", CBOE_PAYLOAD)

        assert len(df) == 2
        assert sorted(df["option_right"]) == ["C", "P"]

    def test_derives_mid_from_the_quote(self):
        conn = CboeConnector()

        df = conn._parse_options_data("SPY", CBOE_PAYLOAD)
        call = df[df["option_right"] == "C"].iloc[0]

        assert call["mid"] == pytest.approx((10.5 + 11.0) / 2)

    def test_leaves_mid_empty_when_a_side_is_missing(self):
        """A one-sided quote has no mid; inventing one would overstate the price."""
        payload = {
            "data": {
                "options": {
                    "2024-01-19": {
                        "450.0": {
                            "call": {"quote": {"bid": 10.5}, "greeks": {}},
                            "put": {"quote": {"bid": 12.0, "ask": 12.5}, "greeks": {}},
                        }
                    }
                }
            }
        }

        df = CboeConnector()._parse_options_data("SPY", payload)

        assert pd.isna(df[df["option_right"] == "C"].iloc[0]["mid"])
        assert df[df["option_right"] == "P"].iloc[0]["mid"] == pytest.approx(12.25)

    def test_carries_the_full_underlying_and_expiry_through(self):
        conn = CboeConnector()

        df = conn._parse_options_data("spy", CBOE_PAYLOAD)

        assert set(df["underlying"]) == {"SPY"}
        assert set(df["expiry"]) == {pd.Timestamp("2024-01-19").date()}

    def test_skips_an_unparseable_expiry_without_losing_the_rest(self):
        payload = {
            "data": {
                "options": {
                    "not-a-date": {"450.0": {"call": {"quote": {}, "greeks": {}}}},
                    "2024-01-19": {
                        "450.0": {"call": {"quote": {"bid": 1.0, "ask": 2.0}, "greeks": {}}}
                    },
                }
            }
        }

        df = CboeConnector()._parse_options_data("SPY", payload)

        assert len(df) == 1
        assert df.iloc[0]["expiry"] == pd.Timestamp("2024-01-19").date()

    def test_skips_an_unparseable_strike(self):
        payload = {
            "data": {
                "options": {
                    "2024-01-19": {
                        "not-a-number": {"call": {"quote": {}, "greeks": {}}},
                        "450.0": {"call": {"quote": {"bid": 1.0, "ask": 2.0}, "greeks": {}}},
                    }
                }
            }
        }

        df = CboeConnector()._parse_options_data("SPY", payload)

        assert len(df) == 1

    def test_skips_an_empty_option_leg(self):
        payload = {
            "data": {
                "options": {
                    "2024-01-19": {
                        "450.0": {
                            "call": None,
                            "put": {"quote": {"bid": 1.0, "ask": 2.0}, "greeks": {}},
                        }
                    }
                }
            }
        }

        df = CboeConnector()._parse_options_data("SPY", payload)

        assert list(df["option_right"]) == ["P"]

    def test_returns_the_declared_columns_for_an_empty_payload(self):
        df = CboeConnector()._parse_options_data("SPY", {"data": {"options": {}}})

        assert df.empty
        assert list(df.columns) == CboeConnector.REQUIRED_COLUMNS

    def test_tolerates_null_greeks_and_quote_blocks(self):
        """CBOE sends explicit nulls; the parser must not choke on them."""
        payload = {
            "data": {
                "options": {
                    "2024-01-19": {
                        "450.0": {"call": {"quote": None, "greeks": None}},
                    }
                }
            }
        }

        df = CboeConnector()._parse_options_data("SPY", payload)

        assert len(df) == 1
        assert pd.isna(df.iloc[0]["bid"])


def _flat_payload(*contracts: str) -> dict:
    """The layout that CBOE publishes, with the same made-up numbers for every contract."""
    numbers = {
        "bid": 10.5,
        "bid_size": 12.0,
        "ask": 11.0,
        "ask_size": 9.0,
        "iv": 0.25,
        "open_interest": 500.0,
        "volume": 100.0,
        "delta": 0.6,
        "gamma": 0.02,
        "vega": 0.15,
        "theta": -0.05,
        "rho": 0.03,
        "theo": 10.7,
        "last_trade_time": None,
    }
    return {"data": {"options": [{"option": contract, **numbers} for contract in contracts]}}


class TestCboeFlatList:
    """CBOE publishes a flat list, with one entry per contract that is named by its OCC symbol."""

    @pytest.mark.parametrize(
        ("underlying", "contract", "expected"),
        [
            # The first three are the worked examples of https://en.wikipedia.org/wiki/Option_symbol
            ("LAMR", "LAMR150117C00052500", ("2015-01-17", 52.5, "C")),
            ("SPX", "SPX141122P01950000", ("2014-11-22", 1950.0, "P")),
            ("AAPL", "AAPL131101C00470000", ("2013-11-01", 470.0, "C")),
            ("brk.b", "BRKB260116C00500000", ("2026-01-16", 500.0, "C")),
        ],
    )
    def test_reads_expiry_strike_and_right_from_the_symbol(self, underlying, contract, expected):
        df = CboeConnector()._parse_options_data(underlying, _flat_payload(contract))

        assert len(df) == 1
        row = df.iloc[0]
        assert (str(row["expiry"]), row["strike"], row["option_right"]) == expected
        assert row["underlying"] == underlying.upper()

    def test_takes_over_the_quote_and_the_greeks(self):
        df = CboeConnector()._parse_options_data("SPY", _flat_payload("SPY260116C00450000"))

        assert list(df.columns) == CboeConnector.REQUIRED_COLUMNS
        assert df.iloc[0].drop(["underlying", "expiry", "strike", "option_right"]).to_dict() == {
            "bid": 10.5,
            "ask": 11.0,
            "mid": 10.75,
            "iv": 0.25,
            "delta": 0.6,
            "gamma": 0.02,
            "vega": 0.15,
            "theta": -0.05,
            "rho": 0.03,
            "volume": 100.0,
            "open_interest": 500.0,
        }

    def test_leaves_out_contracts_that_do_not_deliver_100_shares(self):
        """They can repeat the expiry and strike of a normal contract, but not its price."""
        payload = _flat_payload(
            "AAPL131101C00470000",
            "AAPL7131101C00470000",  # a mini option, from the same page: 10 shares
            "AAPL1131101C00470000",  # adjusted after a corporate action
        )

        df = CboeConnector()._parse_options_data("AAPL", payload)

        assert len(df) == 1


class TestCboeFetch:
    @patch("quantview.data.connectors.cboe.requests.Session.get")
    def test_a_403_ends_the_fetch_with_one_log_line(self, mock_get, caplog):
        mock_get.return_value = _forbidden()
        caplog.set_level("INFO")

        with CboeConnector() as conn:
            df = conn.fetch(["SPY", "QQQ", "DIA"], "", "")

        assert mock_get.call_count == 1
        assert df.empty
        assert list(df.columns) == [*CboeConnector.REQUIRED_COLUMNS, "snapshot_ts"]
        started, *ended = caplog.messages
        assert started == "Fetching CBOE options chains for 3 symbols"
        assert ended == ["CBOE refused the options of SPY, skipping the others: HTTP 403 Forbidden"]

    @patch("quantview.data.connectors.cboe.requests.Session.get")
    def test_keeps_the_chains_from_before_a_403(self, mock_get):
        mock_get.side_effect = [_response(CBOE_PAYLOAD), _forbidden()]

        with CboeConnector() as conn:
            df = conn.fetch(["SPY", "QQQ", "DIA"], "", "")

        assert set(df["underlying"]) == {"SPY"}
        assert mock_get.call_count == 2

    @patch("quantview.data.connectors.cboe.requests.Session.get")
    def test_gives_up_when_nothing_arrives(self, mock_get, no_retry_sleep):
        """Five tries per symbol for all of them would take over two hours if they time out."""
        mock_get.side_effect = requests.ConnectionError("down")

        with CboeConnector() as conn:
            df = conn.fetch([f"S{i}" for i in range(50)], "", "")

        assert df.empty
        assert mock_get.call_count == 3 * CboeConnector.MAX_RETRIES

    @patch("quantview.data.connectors.cboe.requests.Session.get")
    def test_returns_one_row_per_contract(self, mock_get):
        mock_get.return_value = _response(CBOE_PAYLOAD)

        with CboeConnector() as conn:
            df = conn.fetch(["SPY"], "2024-01-01", "2024-01-31")

        assert len(df) == 2

    @patch("quantview.data.connectors.cboe.requests.Session.get")
    def test_stamps_a_snapshot_timestamp(self, mock_get):
        mock_get.return_value = _response(CBOE_PAYLOAD)

        with CboeConnector() as conn:
            df = conn.fetch(["SPY"], "2024-01-01", "2024-01-31")

        assert "snapshot_ts" in df.columns
        assert pd.api.types.is_datetime64_any_dtype(df["snapshot_ts"])

    @patch("quantview.data.connectors.cboe.requests.Session.get")
    def test_concatenates_across_symbols(self, mock_get):
        mock_get.return_value = _response(CBOE_PAYLOAD)

        with CboeConnector() as conn:
            df = conn.fetch(["SPY", "QQQ"], "2024-01-01", "2024-01-31")

        assert set(df["underlying"]) == {"SPY", "QQQ"}

    @patch("quantview.data.connectors.cboe.requests.Session.get")
    def test_one_failing_symbol_does_not_lose_the_other(self, mock_get, no_retry_sleep):
        """A single unreachable symbol must not empty the whole result."""
        good = _response(CBOE_PAYLOAD)

        def get(url, **kwargs):
            if "/BAD.json" in url:
                bad = MagicMock()
                bad.raise_for_status.side_effect = RuntimeError("503 from CBOE")
                return bad
            return good

        mock_get.side_effect = get

        with CboeConnector(cache_ttl=0) as conn:
            df = conn.fetch(["BAD", "SPY"], "2024-01-01", "2024-01-31")

        assert set(df["underlying"]) == {"SPY"}

    @patch("quantview.data.connectors.cboe.requests.Session.get")
    def test_returns_the_declared_columns_when_everything_fails(self, mock_get, no_retry_sleep):
        bad = MagicMock()
        bad.raise_for_status.side_effect = RuntimeError("down")
        mock_get.return_value = bad

        with CboeConnector(cache_ttl=0) as conn:
            df = conn.fetch(["SPY"], "2024-01-01", "2024-01-31")

        assert df.empty
        assert list(df.columns) == [*CboeConnector.REQUIRED_COLUMNS, "snapshot_ts"]

    @patch("quantview.data.connectors.cboe.requests.Session.get")
    def test_a_repeat_request_is_served_from_cache(self, mock_get):
        mock_get.return_value = _response(CBOE_PAYLOAD)

        with CboeConnector(cache_ttl=300) as conn:
            conn.fetch(["SPY"], "2024-01-01", "2024-01-31")
            calls_after_first = mock_get.call_count
            conn.fetch(["SPY"], "2024-01-01", "2024-01-31")

        assert mock_get.call_count == calls_after_first

    @patch("quantview.data.connectors.cboe.requests.Session.get")
    def test_a_different_symbol_list_bypasses_the_cache(self, mock_get):
        """The cache key is the symbol set, so new symbols must trigger a fetch."""
        mock_get.return_value = _response(CBOE_PAYLOAD)

        with CboeConnector(cache_ttl=300) as conn:
            conn.fetch(["SPY"], "2024-01-01", "2024-01-31")
            conn.fetch(["SPY", "QQQ"], "2024-01-01", "2024-01-31")
            second = mock_get.call_count

        assert second > 1

    @patch("quantview.data.connectors.cboe.requests.Session.get")
    def test_symbol_order_does_not_defeat_the_cache(self, mock_get):
        mock_get.return_value = _response(CBOE_PAYLOAD)

        with CboeConnector(cache_ttl=300) as conn:
            conn.fetch(["SPY", "QQQ"], "2024-01-01", "2024-01-31")
            after_first = mock_get.call_count
            conn.fetch(["QQQ", "SPY"], "2024-01-01", "2024-01-31")

        assert mock_get.call_count == after_first

    @patch("quantview.data.connectors.cboe.requests.Session.get")
    def test_an_empty_symbol_list_short_circuits(self, mock_get):
        with CboeConnector() as conn:
            df = conn.fetch([], "2024-01-01", "2024-01-31")

        assert df.empty
        mock_get.assert_not_called()

    @patch("quantview.data.connectors.cboe.requests.Session.get")
    def test_the_caller_cannot_corrupt_the_cache(self, mock_get):
        """fetch caches a copy; mutating the result must not poison the cache."""
        mock_get.return_value = _response(CBOE_PAYLOAD)

        with CboeConnector(cache_ttl=300) as conn:
            first = conn.fetch(["SPY"], "2024-01-01", "2024-01-31")
            first.loc[:, "underlying"] = "MUTATED"
            second = conn.fetch(["SPY"], "2024-01-01", "2024-01-31")

        assert set(second["underlying"]) == {"SPY"}


class TestCboeUnderlying:
    @patch("quantview.data.connectors.cboe.requests.Session.get")
    def test_reads_the_current_price(self, mock_get):
        mock_get.return_value = _response({"data": {"current_price": 452.25}})

        with CboeConnector() as conn:
            assert conn._fetch_underlying_price("SPY") == pytest.approx(452.25)

    @patch("quantview.data.connectors.cboe.requests.Session.get")
    def test_returns_none_instead_of_raising(self, mock_get):
        """Moneyness is an enrichment; losing it must not fail the chain fetch."""
        bad = MagicMock()
        bad.raise_for_status.side_effect = RuntimeError("404")
        mock_get.return_value = bad

        with CboeConnector() as conn:
            assert conn._fetch_underlying_price("SPY") is None

    @patch("quantview.data.connectors.cboe.requests.Session.get")
    def test_uppercases_the_symbol_in_the_url(self, mock_get):
        mock_get.return_value = _response({"data": {"current_price": 1.0}})

        with CboeConnector() as conn:
            conn._fetch_underlying_price("spy")

        assert "/SPY.json" in mock_get.call_args[0][0]


# --------------------------------------------------------------------------
# Yahoo
# --------------------------------------------------------------------------

# yfinance returns dates as the index name "Date"; the connector resets that index
# to a column before renaming, so the fixture has to carry it.
YAHOO_HISTORY = pd.DataFrame(
    {
        "Open": [150.0, 151.0],
        "High": [152.0, 153.0],
        "Low": [149.0, 150.0],
        "Close": [151.0, 152.0],
        "Volume": [50_000_000, 51_000_000],
        "Adj Close": [151.0, 152.0],
        "Dividends": [0.0, 0.0],
        "Stock Splits": [0.0, 0.0],
    },
    index=pd.DatetimeIndex(pd.to_datetime(["2024-01-02", "2024-01-03"]), name="Date"),
)


class TestYahooFetch:
    @patch("quantview.data.connectors.yahoo.yf.Ticker")
    def test_normalises_yfinance_columns(self, mock_ticker):
        mock_ticker.return_value.history.return_value = YAHOO_HISTORY

        with YahooConnector(cache_ttl=0) as conn:
            df = conn.fetch(["AAPL"], "2024-01-01", "2024-01-05")

        assert list(df.columns) == YahooConnector.REQUIRED_COLUMNS
        assert set(df["symbol"]) == {"AAPL"}

    @patch("quantview.data.connectors.yahoo.yf.Ticker")
    def test_renames_the_awkward_yfinance_names(self, mock_ticker):
        """'Adj Close' and 'Stock Splits' must become schema columns."""
        mock_ticker.return_value.history.return_value = YAHOO_HISTORY

        with YahooConnector(cache_ttl=0) as conn:
            df = conn.fetch(["AAPL"], "2024-01-01", "2024-01-05")

        assert "adj_close" in df.columns
        assert "splits" in df.columns
        assert "Adj Close" not in df.columns

    @patch("quantview.data.connectors.yahoo.yf.Ticker")
    def test_includes_the_date_in_range(self, mock_ticker):
        mock_ticker.return_value.history.return_value = YAHOO_HISTORY

        with YahooConnector(cache_ttl=0) as conn:
            df = conn.fetch(["AAPL"], "2024-01-01", "2024-01-05")

        assert len(df) == 2

    @pytest.mark.parametrize(("end", "asked_end"), [("2024-01-31", "2024-02-01"), ("", None)])
    @patch("quantview.data.connectors.yahoo.yf.Ticker")
    def test_includes_the_end_date(self, mock_ticker, end, asked_end):
        """yfinance stops before its ``end``, so it has to be asked for one day more."""
        mock_ticker.return_value.history.return_value = YAHOO_HISTORY

        with YahooConnector(cache_ttl=0) as conn:
            conn.fetch(["AAPL"], "2024-01-31", end)

        asked = mock_ticker.return_value.history.call_args.kwargs
        assert (asked["start"], asked["end"]) == ("2024-01-31", asked_end)

    @patch("quantview.data.connectors.yahoo.yf.Ticker")
    def test_concatenates_multiple_symbols(self, mock_ticker):
        mock_ticker.return_value.history.return_value = YAHOO_HISTORY

        with YahooConnector(cache_ttl=0) as conn:
            df = conn.fetch(["AAPL", "MSFT"], "2024-01-01", "2024-01-05")

        assert set(df["symbol"]) == {"AAPL", "MSFT"}

    @patch("quantview.data.connectors.yahoo.yf.Ticker")
    def test_an_empty_history_is_not_an_error(self, mock_ticker):
        mock_ticker.return_value.history.return_value = pd.DataFrame()

        with YahooConnector(cache_ttl=0) as conn:
            df = conn.fetch(["AAPL"], "2024-01-01", "2024-01-05")

        assert df.empty
        assert list(df.columns) == YahooConnector.REQUIRED_COLUMNS

    @patch("quantview.data.connectors.yahoo.yf.Ticker")
    def test_an_empty_symbol_list_short_circuits(self, mock_ticker):
        with YahooConnector() as conn:
            df = conn.fetch([], "2024-01-01", "2024-01-05")

        assert df.empty
        mock_ticker.assert_not_called()


# --------------------------------------------------------------------------
# FRED
# --------------------------------------------------------------------------


class TestFredFetch:
    def _connector(self, monkeypatch) -> FredConnector:
        monkeypatch.setattr(FredConnector, "_get_fred", lambda self: MagicMock())
        return FredConnector(api_key="test-key", cache_ttl=0)

    def test_writes_the_three_column_schema(self, monkeypatch):
        conn = self._connector(monkeypatch)
        frame = pd.DataFrame(
            {"date": ["2024-01-02"], "value": [5.25]},
        )
        conn._get_fred().get_series.return_value = frame

        df = conn.fetch(["DGS10"], "2024-01-01", "2024-01-05")

        assert list(df.columns) == FredConnector.REQUIRED_COLUMNS

    def test_reports_a_series_that_comes_back_empty(self, monkeypatch):
        """An empty frame is normal for a holiday window, not a failure."""
        conn = self._connector(monkeypatch)
        conn._get_fred().get_series.return_value = pd.DataFrame(columns=["date", "value"])

        df = conn.fetch(["DGS10"], "2024-01-01", "2024-01-05")

        assert df.empty

    @patch("quantview.data.connectors.fred.Fred")
    def test_leaves_out_a_day_without_a_value(self, mock_fred):
        """FRED lists a holiday with a dot for its value, and fredapi turns that into NaN."""
        mock_fred.return_value.get_series.return_value = pd.Series(
            [4.5, float("nan"), 4.6],
            index=pd.to_datetime(["2024-12-24", "2024-12-25", "2024-12-26"]),
        )

        with FredConnector(api_key="test-key") as conn:
            df = conn.fetch(["DGS10"], "2024-12-24", "2024-12-26")

        assert [str(day) for day in df["date"]] == ["2024-12-24", "2024-12-26"]
        assert list(df["value"]) == [4.5, 4.6]

    @pytest.mark.parametrize(
        ("message", "tries"),
        [
            ("Bad Request.  The value for variable api_key is not registered.", 1),
            (
                "Bad Request.  The value for variable api_key is not a 32 character "
                "alpha-numeric lower-cased string.",
                1,
            ),
            ("Internal Server Error", FredConnector.MAX_RETRIES),
        ],
        ids=["unregistered", "malformed", "other"],
    )
    @patch("fredapi.fred.urlopen")
    def test_asks_only_once_if_the_key_is_refused(
        self, mock_urlopen, no_retry_sleep, message, tries
    ):
        """fredapi raises the same ValueError for every error, with FRED's message in it."""

        def refuse(url):
            body = f'<?xml version="1.0" encoding="utf-8" ?><error code="400" message="{message}"/>'
            raise HTTPError(url, 400, "Bad Request", None, BytesIO(body.encode()))

        mock_urlopen.side_effect = refuse

        with FredConnector(api_key="test-key") as conn:
            df = conn.fetch(["DGS2", "DGS10"], "2024-01-01", "2024-01-05")

        assert df.empty
        assert mock_urlopen.call_count == 2 * tries


# --------------------------------------------------------------------------
# Alpha Vantage
# --------------------------------------------------------------------------

# Keys are Alpha Vantage's own positional names: 1 open, 2 high, 3 low,
# 4 close, 5 adjusted close, 6 volume.
AV_SERIES = {
    "Time Series (Daily)": {
        "2024-01-02": {
            "1. open": "100.0",
            "2. high": "102.0",
            "3. low": "99.0",
            "4. close": "101.0",
            "5. adjusted close": "101.0",
            "6. volume": "1000000",
        },
        "2024-01-05": {
            "1. open": "101.0",
            "2. high": "104.0",
            "3. low": "100.5",
            "4. close": "103.0",
            "5. adjusted close": "103.0",
            "6. volume": "1200000",
        },
        "2023-12-29": {
            "1. open": "98.0",
            "2. high": "99.0",
            "3. low": "97.0",
            "4. close": "98.5",
            "5. adjusted close": "98.5",
            "6. volume": "900000",
        },
    }
}

AV_OVERVIEW = {
    "Symbol": "AAPL",
    "MarketCapitalization": "3000000000000",
    "PERatio": "28.5",
    "EPS": "6.25",
    "DividendYield": "0.005",
    "Beta": "1.2",
    "52WeekHigh": "199.62",
}

AV_INCOME = {
    "annualReports": [
        {
            "fiscalDateEnding": "2023-09-30",
            "totalRevenue": "383285000000",
            "grossProfit": "169148000000",
            "netIncome": "96995000000",
            "operatingIncome": "114301000000",
            "ebitda": "123489000000",
        }
    ]
}

AV_BALANCE = {
    "annualReports": [
        {
            "fiscalDateEnding": "2023-09-30",
            "totalAssets": "352583000000",
            "totalLiabilities": "290437000000",
            "totalShareholderEquity": "62146000000",
            "cashAndCashEquivalents": "29965000000",
        }
    ]
}


def _av_connector(monkeypatch, responses: dict) -> AlphaVantageConnector:
    """An Alpha Vantage connector whose HTTP layer is a routing table."""
    conn = AlphaVantageConnector(api_key="test-key", cache_ttl=0, premium=False)

    def request(params, **kwargs):
        fn = params["function"]
        if fn not in responses:
            raise RuntimeError(f"unexpected function {fn}")
        return responses[fn]

    monkeypatch.setattr(conn, "_make_request", request)
    return conn


class TestAlphaVantageErrors:
    @pytest.mark.parametrize(
        "payload,expected",
        [
            ({"Error Message": "Invalid API call"}, "API error"),
            ({"Note": "Thank you for using Alpha Vantage"}, "rate limit"),
            ({"Information": "premium endpoint"}, "info"),
        ],
    )
    def test_api_error_responses_raise_rather_than_return_empty(
        self, payload, expected, monkeypatch
    ):
        """Alpha Vantage reports failures with HTTP 200; ignoring that yields
        a silently empty frame that looks like a symbol with no history."""
        conn = AlphaVantageConnector(api_key="test-key")
        monkeypatch.setattr(conn, "_rate_limit", lambda: None)
        conn._session = _session_returning(payload)

        with pytest.raises(ValueError, match=expected):
            conn._make_request({"function": "OVERVIEW", "symbol": "AAPL"})

    def test_the_specific_error_wins_over_the_subscription_notice(self, monkeypatch):
        """A free-tier premium call carries both keys; the reason matters more."""
        conn = AlphaVantageConnector(api_key="test-key")
        monkeypatch.setattr(conn, "_rate_limit", lambda: None)
        conn._session = _session_returning(
            {
                "Information": "This is a premium endpoint.",
                "Error Message": "Invalid API call",
            }
        )

        with pytest.raises(ValueError, match="Invalid API call"):
            conn._make_request({"function": "TIME_SERIES_INTRADAY", "symbol": "AAPL"})

    def test_a_rate_limit_surfaces_rather_than_returning_nothing(self, monkeypatch, no_retry_sleep):
        """Retrying a rate limit just burns quota; the frame comes back empty."""
        conn = AlphaVantageConnector(api_key="test-key", cache_ttl=0)

        def request(params, **kwargs):
            raise ValueError("Alpha Vantage rate limit: slow down")

        monkeypatch.setattr(conn, "_make_request", request)

        df = conn.fetch(["AAPL"], "2024-01-01", "2024-01-05")

        assert df.empty
        assert list(df.columns) == AlphaVantageConnector.EQUITY_COLUMNS


def _av_answering(monkeypatch, answer) -> tuple[AlphaVantageConnector, list]:
    """A connector that gets ``answer(function, symbol)`` from the web, and what it asked for."""
    conn = AlphaVantageConnector(api_key="test-key", cache_ttl=0)
    monkeypatch.setattr(conn, "_rate_limit", lambda: None)
    asked = []

    def get(url, params, timeout):
        asked.append((params["function"], params["symbol"]))
        reply = answer(params["function"], params["symbol"])
        return _forbidden() if reply == 403 else _response(reply)

    monkeypatch.setattr(conn._session, "get", get)
    return conn, asked


AV_REFUSALS = [
    pytest.param({"Error Message": "the parameter apikey is invalid or missing."}, id="error"),
    pytest.param({"Information": "This is a premium endpoint."}, id="information"),
    pytest.param({"Note": "Our standard API rate limit is 25 requests per day."}, id="note"),
    pytest.param(403, id="403"),
]
AV_REPORTS = {"OVERVIEW": AV_OVERVIEW, "INCOME_STATEMENT": AV_INCOME, "BALANCE_SHEET": AV_BALANCE}


class TestAlphaVantageRefusals:
    """A refusal is an answer: the same request is not made twice, and a closed source is left."""

    symbols = tuple(f"S{i}" for i in range(20))

    @pytest.mark.parametrize("refusal", AV_REFUSALS)
    def test_leaves_the_prices_when_all_are_refused(self, monkeypatch, refusal):
        conn, asked = _av_answering(monkeypatch, lambda function, symbol: refusal)

        df = conn.fetch(list(self.symbols), "2024-01-01", "2024-01-31")

        assert df.empty
        assert asked == [("TIME_SERIES_DAILY_ADJUSTED", symbol) for symbol in self.symbols[:3]]

    @pytest.mark.parametrize("refusal", AV_REFUSALS)
    def test_leaves_the_fundamentals_when_all_are_refused(self, monkeypatch, refusal):
        conn, asked = _av_answering(monkeypatch, lambda function, symbol: refusal)

        df = conn.fetch_fundamentals(list(self.symbols))

        assert df.empty
        assert asked == [(function, "S0") for function in AV_REPORTS]

    def test_an_unknown_symbol_does_not_cost_the_others(self, monkeypatch):
        conn, asked = _av_answering(
            monkeypatch,
            lambda function, symbol: (
                {"Error Message": "Invalid API call."} if symbol == "S0" else AV_SERIES
            ),
        )

        df = conn.fetch(list(self.symbols), "2024-01-01", "2024-01-31")

        assert set(df["symbol"]) == set(self.symbols[1:])
        assert len(asked) == len(self.symbols)

    def test_a_symbol_without_a_single_report_does_not_cost_the_others(self, monkeypatch):
        conn, _ = _av_answering(
            monkeypatch,
            lambda function, symbol: (
                {"Error Message": "Invalid API call."} if symbol == "S1" else AV_REPORTS[function]
            ),
        )

        df = conn.fetch_fundamentals(list(self.symbols))

        assert set(df["symbol"]) == set(self.symbols) - {"S1"}

    def test_a_premium_report_does_not_cost_the_free_ones(self, monkeypatch):
        """A free key gets the statements, but not the overview."""
        conn, asked = _av_answering(
            monkeypatch,
            lambda function, symbol: (
                {"Information": "This is a premium endpoint."}
                if function == "OVERVIEW"
                else AV_REPORTS[function]
            ),
        )

        df = conn.fetch_fundamentals(list(self.symbols))

        assert set(df["symbol"]) == set(self.symbols)
        assert set(df["period"]) == {"annual"}
        assert len(asked) == 3 * len(self.symbols)

    def test_stops_soon_after_the_limit_of_the_day(self, monkeypatch):
        conn, asked = _av_answering(
            monkeypatch,
            lambda function, symbol: (
                AV_REPORTS[function]
                if symbol in self.symbols[:8]
                else {"Information": "Our standard API rate limit is 25 requests per day."}
            ),
        )

        df = conn.fetch_fundamentals(list(self.symbols))

        assert set(df["symbol"]) == set(self.symbols[:8])
        assert len(asked) == 3 * 8 + 9

    @pytest.mark.parametrize(
        "fetch",
        [
            lambda conn: conn.fetch(["AAPL", "MSFT"], "2024-01-01", "2024-01-31"),
            lambda conn: conn.fetch_fundamentals(["AAPL", "MSFT"]),
        ],
        ids=["prices", "fundamentals"],
    )
    def test_without_a_key_it_says_so_once_and_asks_nothing(self, monkeypatch, caplog, fetch):
        conn, asked = _av_answering(monkeypatch, lambda function, symbol: {})
        conn.api_key = None
        caplog.set_level("INFO")

        assert fetch(conn).empty
        assert asked == []
        assert len(caplog.messages) == 1
        assert caplog.messages[0].startswith("No Alpha Vantage API key")


class TestAlphaVantageKey:
    """The key is part of every URL, and Alpha Vantage names it in the answer about its limit."""

    key = "MADEUPKEY0123456"

    @pytest.fixture
    def server(self, monkeypatch):
        """Alpha Vantage on this machine, so that requests and urllib3 write their own messages."""
        test = self
        test.asked = []

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                test.asked.append(self.path)
                status, answer, *header_lines = test.answer
                self.send_response(status)
                self.flush_headers()
                self.wfile.writelines(header_lines)
                self.end_headers()
                self.wfile.write(json.dumps(answer).encode())

            def log_message(self, *args):
                pass

        with HTTPServer(("127.0.0.1", 0), Handler) as server:
            threading.Thread(target=server.serve_forever, daemon=True).start()
            monkeypatch.setenv("NO_PROXY", "127.0.0.1")
            monkeypatch.setattr(
                "quantview.data.connectors.alphavantage.ALPHA_VANTAGE_BASE_URL",
                f"http://127.0.0.1:{server.server_port}/query",
            )
            yield server
            server.shutdown()

    @pytest.mark.parametrize(
        ("answer", "reason"),
        [
            ((500, {}), "500 Server Error"),
            ((403, {}), "HTTP 403 Forbidden"),
            (
                (
                    200,
                    {"Information": f"We have detected your API key as {key} and our limit is 25."},
                ),
                "and our limit is 25.",
            ),
            ((500, {}, b"a header without a colon\r\n"), "Failed to parse headers"),
            (None, "Connection refused"),
        ],
        ids=["500", "403", "limit", "malformed header", "no connection"],
    )
    def test_a_failed_request_keeps_the_key_out_of_the_log(
        self, server, no_retry_sleep, caplog, answer, reason
    ):
        """At DEBUG too, where urllib3 logs every URL. The log file gets what caplog gets."""
        self.answer = answer
        if answer is None:
            server.shutdown()
            server.server_close()
        caplog.set_level("DEBUG")

        with AlphaVantageConnector(api_key=self.key, cache_ttl=0) as conn:
            conn.fetch(["AAPL"], "2024-01-01", "2024-01-31")
            conn.fetch_fundamentals(["AAPL"])
            with pytest.raises((requests.RequestException, ValueError)) as failure:
                conn._make_request({"function": "OVERVIEW", "symbol": "AAPL"})

        assert all(f"apikey={self.key}" in path for path in self.asked)
        assert bool(self.asked) == (answer is not None)
        assert reason in caplog.text
        assert self.key not in caplog.text
        assert self.key not in "".join(traceback.format_exception(failure.value))


class TestAlphaVantageDaily:
    def test_maps_the_positional_keys_to_named_columns(self, monkeypatch):
        conn = _av_connector(monkeypatch, {"TIME_SERIES_DAILY_ADJUSTED": AV_SERIES})

        df = conn.fetch(["AAPL"], "2024-01-01", "2024-01-31")

        assert list(df.columns) == AlphaVantageConnector.EQUITY_COLUMNS
        assert df.iloc[0]["open"] == pytest.approx(100.0)
        assert df.iloc[0]["volume"] == 1_000_000

    def test_filters_to_the_requested_window(self, monkeypatch):
        """The API returns full history; the caller's window has to be honoured."""
        conn = _av_connector(monkeypatch, {"TIME_SERIES_DAILY_ADJUSTED": AV_SERIES})

        df = conn.fetch(["AAPL"], "2024-01-01", "2024-01-31")

        assert len(df) == 2
        assert all(d >= pd.Timestamp("2024-01-01").date() for d in df["date"])

    def test_inclusive_of_both_endpoints(self, monkeypatch):
        conn = _av_connector(monkeypatch, {"TIME_SERIES_DAILY_ADJUSTED": AV_SERIES})

        df = conn.fetch(["AAPL"], "2024-01-02", "2024-01-05")

        assert len(df) == 2

    def test_sorts_by_date(self, monkeypatch):
        conn = _av_connector(monkeypatch, {"TIME_SERIES_DAILY_ADJUSTED": AV_SERIES})

        df = conn.fetch(["AAPL"], "2024-01-01", "2024-01-31")

        assert list(df["date"]) == sorted(df["date"])

    def test_an_empty_time_series_yields_the_declared_columns(self, monkeypatch):
        conn = _av_connector(monkeypatch, {"TIME_SERIES_DAILY_ADJUSTED": {}})

        df = conn.fetch(["AAPL"], "2024-01-01", "2024-01-31")

        assert df.empty
        assert list(df.columns) == AlphaVantageConnector.EQUITY_COLUMNS

    def test_a_window_that_matches_nothing_yields_the_declared_columns(self, monkeypatch):
        conn = _av_connector(monkeypatch, {"TIME_SERIES_DAILY_ADJUSTED": AV_SERIES})

        df = conn.fetch(["AAPL"], "2020-01-01", "2020-01-31")

        assert df.empty
        assert list(df.columns) == AlphaVantageConnector.EQUITY_COLUMNS

    def test_a_repeat_request_is_served_from_cache(self, monkeypatch):
        conn = _av_connector(monkeypatch, {"TIME_SERIES_DAILY_ADJUSTED": AV_SERIES})
        conn.cache_ttl = 300
        conn.fetch(["AAPL"], "2024-01-01", "2024-01-31")

        def explode(params, **kwargs):  # pragma: no cover - must not be reached
            raise AssertionError("the cache should have answered")

        monkeypatch.setattr(conn, "_make_request", explode)
        again = conn.fetch(["AAPL"], "2024-01-01", "2024-01-31")

        assert len(again) == 2


class TestAlphaVantageFundamentals:
    def test_flattens_the_overview_into_metric_rows(self, monkeypatch):
        conn = _av_connector(
            monkeypatch,
            {"OVERVIEW": AV_OVERVIEW, "INCOME_STATEMENT": AV_INCOME, "BALANCE_SHEET": AV_BALANCE},
        )

        df = conn.fetch_fundamentals(["AAPL"])

        assert list(df.columns) == AlphaVantageConnector.FUNDAMENTAL_COLUMNS
        assert set(df["period"]) == {"ttm", "annual"}

    def test_renames_the_metrics_to_snake_case(self, monkeypatch):
        conn = _av_connector(
            monkeypatch,
            {"OVERVIEW": AV_OVERVIEW, "INCOME_STATEMENT": AV_INCOME, "BALANCE_SHEET": AV_BALANCE},
        )

        df = conn.fetch_fundamentals(["AAPL"])

        assert "market_cap" in set(df["metric"])
        assert "pe_ratio" in set(df["metric"])
        assert "totalrevenue" in set(df["metric"])

    def test_skips_the_literal_string_none_the_api_sends(self, monkeypatch):
        """Alpha Vantage sends the string "None" for a missing value."""
        conn = _av_connector(
            monkeypatch,
            {"OVERVIEW": {**AV_OVERVIEW, "BookValue": "None"}},
        )

        df = conn.fetch_fundamentals(["AAPL"])

        assert "book_value_per_share" not in set(df["metric"])

    def test_one_failing_report_does_not_lose_the_others(self, monkeypatch):
        def request(params, **kwargs):
            if params["function"] == "OVERVIEW":
                raise RuntimeError("upstream 500")
            if params["function"] == "INCOME_STATEMENT":
                return AV_INCOME
            return AV_BALANCE

        conn = AlphaVantageConnector(api_key="test-key", cache_ttl=0)
        monkeypatch.setattr(conn, "_make_request", request)

        df = conn.fetch_fundamentals(["AAPL"])

        # The statements that did arrive are still reported.
        assert "totalrevenue" in set(df["metric"])
        assert "market_cap" not in set(df["metric"])

    def test_no_api_key_yields_the_declared_columns(self):
        conn = AlphaVantageConnector(api_key=None)

        df = conn.fetch_fundamentals(["AAPL"])

        assert df.empty
        assert list(df.columns) == AlphaVantageConnector.FUNDAMENTAL_COLUMNS

    def test_an_empty_symbol_list_short_circuits(self, monkeypatch):
        conn = _av_connector(monkeypatch, {})

        assert conn.fetch_fundamentals([]).empty
