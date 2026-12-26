"""Tests for QuantView data ingestion pipeline."""

import contextlib
import json
from datetime import datetime, timedelta
from types import SimpleNamespace
from typing import ClassVar
from unittest.mock import MagicMock, patch
from zoneinfo import ZoneInfo

import duckdb
import pandas as pd
import pytest
import requests

from quantview.data.ingest import (
    fetch_and_store_alphavantage_equities,
    fetch_and_store_cboe_options,
    fetch_and_store_fred_rates,
    fetch_and_store_fundamentals,
    fetch_and_store_yahoo_equities,
    init_schema,
    insert_idempotent,
    process_corporate_actions,
    refresh_materialized_views,
    run_daily_ingest,
    run_intraday_ingest,
    run_scheduler,
)


@pytest.fixture
def mem_conn():
    """Create an in-memory DuckDB connection for testing."""
    conn = duckdb.connect(":memory:")
    conn.execute("PRAGMA threads=4")
    # Initialize the schema
    init_schema(conn, force=True)
    yield conn
    conn.close()


@pytest.fixture
def sample_yahoo_data():
    """Create sample Yahoo Finance data for testing."""
    return pd.DataFrame(
        {
            "symbol": ["AAPL", "AAPL", "MSFT", "MSFT"],
            "date": pd.to_datetime(["2024-01-01", "2024-01-02", "2024-01-01", "2024-01-02"]).date,
            "open": [100.0, 101.0, 200.0, 201.0],
            "high": [102.0, 103.0, 202.0, 203.0],
            "low": [99.0, 100.0, 199.0, 200.0],
            "close": [101.0, 102.0, 201.0, 202.0],
            "volume": [1000000, 1100000, 2000000, 2100000],
            "adj_close": [101.0, 102.0, 201.0, 202.0],
            "dividends": [0.0, 0.0, 0.0, 0.0],
            "splits": [1.0, 1.0, 1.0, 1.0],
        }
    )


@pytest.fixture
def sample_fred_data():
    """Create sample FRED data for testing."""
    return pd.DataFrame(
        {
            "series_id": ["DGS10", "DGS10", "DGS2", "DGS2"],
            "date": pd.to_datetime(["2024-01-01", "2024-01-02", "2024-01-01", "2024-01-02"]).date,
            "value": [4.5, 4.6, 4.0, 4.1],
        }
    )


@pytest.fixture
def sample_cboe_data():
    """Create sample CBOE options data for testing."""
    now = pd.Timestamp.now()
    return pd.DataFrame(
        {
            "underlying": ["SPY", "SPY", "SPY", "SPY"],
            "expiry": pd.to_datetime(["2024-01-19", "2024-01-19", "2024-01-19", "2024-01-19"]).date,
            "strike": [450.0, 450.0, 455.0, 455.0],
            "option_right": ["C", "P", "C", "P"],
            "bid": [10.5, 5.0, 8.0, 6.5],
            "ask": [11.0, 5.5, 8.5, 7.0],
            "mid": [10.75, 5.25, 8.25, 6.75],
            "iv": [0.25, 0.28, 0.24, 0.27],
            "delta": [0.6, -0.4, 0.55, -0.45],
            "gamma": [0.02, 0.02, 0.018, 0.019],
            "vega": [0.15, 0.15, 0.14, 0.14],
            "theta": [-0.05, -0.04, -0.045, -0.038],
            "rho": [0.03, -0.02, 0.028, -0.018],
            "volume": [100, 50, 80, 60],
            "open_interest": [500, 300, 400, 350],
            "snapshot_ts": [now, now, now, now],
        }
    )


NEW_YORK = ZoneInfo("America/New_York")


def _bars(index_name: str, rows: list[tuple]) -> pd.DataFrame:
    """Lay rows out as yfinance does: New York times in the index, one column per field."""
    columns = ["Open", "High", "Low", "Close", "Adj Close", "Volume", "Dividends", "Stock Splits"]
    index = pd.DatetimeIndex([row[0] for row in rows], name=index_name).tz_localize(NEW_YORK)
    return pd.DataFrame([row[1:] for row in rows], columns=columns, index=index)


def _without_prices(bars: pd.DataFrame) -> pd.DataFrame:
    """The bars before Yahoo has prices for them: only their dividends and splits are left."""
    prices = ["Open", "High", "Low", "Close", "Adj Close"]
    return bars.assign(**dict.fromkeys(prices, float("nan")), Volume=0)


class FakeTicker:
    """yfinance.Ticker with made-up bars and the habits the price jobs depend on.

    ``end`` is exclusive, 'Adj Close' is left out unless ``auto_adjust=False`` is passed,
    'Stock Splits' is 0.0, not 1.0, without a split, a day's dividend and split are on its
    first 5-minute bar, and an empty bar is kept if it has one of the two.
    """

    unpriced: ClassVar[set[str]] = set()  # Symbols that Yahoo has no prices for

    # A normal day, a 4-for-1 split, a dividend, and the official bar of the day below.
    daily = _bars(
        "Date",
        [
            ("2024-03-04", 100.0, 102.0, 99.0, 101.0, 100.5, 4100, 0.0, 0.0),
            ("2024-03-05", 101.0, 103.0, 100.0, 102.0, 101.5, 4200, 0.0, 4.0),
            ("2024-03-06", 102.0, 104.0, 101.0, 103.0, 103.0, 4300, 0.25, 0.0),
            ("2024-03-07", 103.0, 106.25, 100.75, 102.0, 102.0, 5000, 0.5, 2.0),
        ],
    )
    five_minute = _bars(
        "Datetime",
        [
            ("2024-03-07 09:30", 103.0, 104.5, 102.5, 104.0, 104.0, 1000, 0.5, 2.0),
            ("2024-03-07 09:35", 104.0, 106.0, 103.5, 105.0, 105.0, 700, 0.0, 0.0),
            ("2024-03-07 09:40", 105.0, 105.5, 101.0, 101.5, 101.5, 900, 0.0, 0.0),
            ("2024-03-07 09:45", 101.5, 102.0, 101.25, 101.75, 101.75, 400, 0.0, 0.0),
        ],
    )

    def __init__(self, symbol):
        self.symbol = symbol

    def history(
        self, period=None, interval="1d", start=None, end=None, auto_adjust=True, actions=True
    ):
        bars = self.five_minute if interval == "5m" else self.daily
        if start is not None:
            bars = bars[bars.index >= pd.Timestamp(start, tz=NEW_YORK)]
        if end is not None:
            bars = bars[bars.index < pd.Timestamp(end, tz=NEW_YORK)]
        if self.symbol in self.unpriced:
            bars = _without_prices(bars)
        return bars.drop(columns="Adj Close") if auto_adjust else bars.copy()


@pytest.fixture
def price_conn(mem_conn, monkeypatch):
    """A schema with two active symbols and made-up Yahoo bars. Every other source is silent."""
    monkeypatch.setattr("quantview.data.connectors.yahoo.yf.Ticker", FakeTicker)
    monkeypatch.setattr("quantview.data.ingest.get_active_symbols", lambda conn: ["AAPL", "MSFT"])
    monkeypatch.setattr("quantview.data.ingest.process_alerts", lambda conn: {})
    for source in ("fred_rates", "cboe_options", "alphavantage_equities", "fundamentals"):
        monkeypatch.setattr(f"quantview.data.ingest.fetch_and_store_{source}", lambda *args: 0)
    return mem_conn


def _set_clock(monkeypatch, new_york_time: str) -> None:
    """Make the ingest module believe it is that time in New York."""

    class Clock(datetime):
        @classmethod
        def now(cls, tz=None):
            return cls.fromisoformat(new_york_time).replace(tzinfo=NEW_YORK)

    monkeypatch.setattr("quantview.data.ingest.datetime", Clock)


def _stored_prices(conn, day: str | None = None) -> list[tuple]:
    """Every stored bar, or those of one day."""
    rows = conn.execute("""
        SELECT symbol, date::VARCHAR, open, high, low, close, adj_close, volume, dividends, splits
        FROM raw.yahoo_equities ORDER BY symbol, date
    """).fetchall()
    return [row for row in rows if day in (None, row[1])]


class TestInsertIdempotent:
    """Test idempotent insert functionality."""

    def test_insert_new_rows(self, mem_conn):
        """Test inserting new rows."""
        df = pd.DataFrame(
            {
                "symbol": ["TEST1", "TEST2"],
                "date": pd.to_datetime(["2024-01-01", "2024-01-01"]).date,
                "value": [1.0, 2.0],
            }
        )
        # Create a test table
        mem_conn.execute("""
            CREATE TABLE test_table (
                symbol VARCHAR NOT NULL,
                date DATE NOT NULL,
                value DOUBLE NOT NULL,
                PRIMARY KEY (symbol, date)
            )
        """)
        rows = insert_idempotent(mem_conn, "test_table", df, ["symbol", "date"])
        assert rows == 2
        count = mem_conn.execute("SELECT COUNT(*) FROM test_table").fetchone()[0]
        assert count == 2

    def test_insert_duplicate_ignored(self, mem_conn):
        """Test that duplicate rows are handled (update on conflict)."""
        mem_conn.execute("""
            CREATE TABLE test_table (
                symbol VARCHAR NOT NULL,
                date DATE NOT NULL,
                value DOUBLE NOT NULL,
                PRIMARY KEY (symbol, date)
            )
        """)
        # Insert initial data
        df1 = pd.DataFrame(
            {
                "symbol": ["TEST1"],
                "date": pd.to_datetime(["2024-01-01"]).date,
                "value": [1.0],
            }
        )
        insert_idempotent(mem_conn, "test_table", df1, ["symbol", "date"])

        # Insert same key with different value
        df2 = pd.DataFrame(
            {
                "symbol": ["TEST1"],
                "date": pd.to_datetime(["2024-01-01"]).date,
                "value": [2.0],
            }
        )
        insert_idempotent(mem_conn, "test_table", df2, ["symbol", "date"])

        # Should have updated the value
        result = mem_conn.execute("SELECT value FROM test_table WHERE symbol = 'TEST1'").fetchone()
        assert result[0] == 2.0  # Updated value
        count = mem_conn.execute("SELECT COUNT(*) FROM test_table").fetchone()[0]
        assert count == 1  # No duplicate row

    def test_insert_empty_dataframe(self, mem_conn):
        """Test inserting empty DataFrame."""
        mem_conn.execute("""
            CREATE TABLE test_table (
                symbol VARCHAR NOT NULL,
                date DATE NOT NULL,
                value DOUBLE NOT NULL,
                PRIMARY KEY (symbol, date)
            )
        """)
        df = pd.DataFrame({"symbol": [], "date": [], "value": []})
        rows = insert_idempotent(mem_conn, "test_table", df, ["symbol", "date"])
        assert rows == 0


class TestRefreshMaterializedViews:
    """Test materialized view refresh."""

    def test_refresh_views(self, mem_conn):
        """Test that refresh_materialized_views runs without error."""
        refresh_materialized_views(mem_conn)
        # In DuckDB, views are always current, so this is a no-op
        # Just verify it doesn't raise


class TestFetchAndStoreYahooEquities:
    """Test Yahoo equities fetch and store."""

    @patch("quantview.data.ingest.YahooConnector")
    def test_fetch_and_store_yahoo_success(self, mock_connector_class, mem_conn, sample_yahoo_data):
        """Test successful Yahoo equities fetch and store."""
        mock_connector = MagicMock()
        mock_connector_class.return_value.__enter__.return_value = mock_connector
        mock_connector.fetch.return_value = sample_yahoo_data

        rows = fetch_and_store_yahoo_equities(
            mem_conn, ["AAPL", "MSFT"], "2024-01-01", "2024-01-02"
        )

        assert rows == 4
        mock_connector.fetch.assert_called_once_with(["AAPL", "MSFT"], "2024-01-01", "2024-01-02")
        # Verify data was inserted
        count = mem_conn.execute("SELECT COUNT(*) FROM raw.yahoo_equities").fetchone()[0]
        assert count == 4

    @patch("quantview.data.ingest.YahooConnector")
    def test_fetch_and_store_yahoo_empty(self, mock_connector_class, mem_conn):
        """Test handling empty Yahoo data."""
        mock_connector = MagicMock()
        mock_connector_class.return_value.__enter__.return_value = mock_connector
        mock_connector.fetch.return_value = pd.DataFrame()

        rows = fetch_and_store_yahoo_equities(mem_conn, ["AAPL"], "2024-01-01", "2024-01-01")

        assert rows == 0


class TestFetchAndStoreFredRates:
    """Test FRED rates fetch and store."""

    @patch("quantview.data.ingest.FredConnector")
    def test_fetch_and_store_fred_success(self, mock_connector_class, mem_conn, sample_fred_data):
        """Test successful FRED rates fetch and store."""
        mock_connector = MagicMock()
        mock_connector_class.return_value.__enter__.return_value = mock_connector
        mock_connector.fetch.return_value = sample_fred_data

        rows = fetch_and_store_fred_rates(mem_conn, ["DGS10", "DGS2"], "2024-01-01", "2024-01-02")

        assert rows == 4
        mock_connector.fetch.assert_called_once_with(["DGS10", "DGS2"], "2024-01-01", "2024-01-02")
        count = mem_conn.execute("SELECT COUNT(*) FROM raw.fred_rates").fetchone()[0]
        assert count == 4


class TestFetchAndStoreCboeOptions:
    """Test CBOE options fetch and store."""

    @patch("quantview.data.ingest.CboeConnector")
    def test_fetch_and_store_cboe_success(self, mock_connector_class, mem_conn, sample_cboe_data):
        """Test successful CBOE options fetch and store."""
        mock_connector = MagicMock()
        mock_connector_class.return_value.__enter__.return_value = mock_connector
        mock_connector.fetch.return_value = sample_cboe_data

        rows = fetch_and_store_cboe_options(mem_conn, ["SPY"])

        assert rows == 4
        mock_connector.fetch.assert_called_once_with(["SPY"], "", "")
        count = mem_conn.execute("SELECT COUNT(*) FROM raw.cboe_options").fetchone()[0]
        assert count == 4

    @patch("quantview.data.connectors.cboe.requests.Session.get")
    def test_stores_the_flat_list_that_cboe_publishes(self, mock_get, mem_conn):
        """An adjusted contract must not take the place of the normal one with the same key."""
        numbers = {"bid": 10.5, "ask": 11.0, "volume": 100.0, "open_interest": 500.0}
        mock_get.return_value.json.return_value = {
            "data": {
                "options": [
                    {"option": "BABA2260116C00167500", **numbers, "bid": 20.0, "ask": 21.0},
                    {"option": "BABA260116C00167500", **numbers},
                    {"option": "BABA260116P00167500", **numbers},
                ]
            }
        }

        fetch_and_store_cboe_options(mem_conn, ["BABA"])

        stored = mem_conn.execute("""
            SELECT underlying, expiry::VARCHAR, strike, option_right, mid, volume, open_interest
            FROM raw.cboe_options ORDER BY option_right
        """).fetchall()
        assert stored == [
            ("BABA", "2026-01-16", 167.5, "C", 10.75, 100, 500),
            ("BABA", "2026-01-16", 167.5, "P", 10.75, 100, 500),
        ]


class TestFetchAndStoreAlphaVantageEquities:
    """Test Alpha Vantage equities fetch and store."""

    @patch("quantview.data.ingest.AlphaVantageConnector")
    def test_fetch_and_store_av_success(self, mock_connector_class, mem_conn):
        """Test successful Alpha Vantage equities fetch and store."""
        sample_data = pd.DataFrame(
            {
                "symbol": ["AAPL", "AAPL"],
                "date": pd.to_datetime(["2024-01-01", "2024-01-02"]).date,
                "open": [100.0, 101.0],
                "high": [102.0, 103.0],
                "low": [99.0, 100.0],
                "close": [101.0, 102.0],
                "volume": [1000000, 1100000],
            }
        )
        mock_connector = MagicMock()
        mock_connector_class.return_value.__enter__.return_value = mock_connector
        mock_connector.fetch.return_value = sample_data

        rows = fetch_and_store_alphavantage_equities(mem_conn, ["AAPL"], "2024-01-01", "2024-01-02")

        assert rows == 2
        count = mem_conn.execute("SELECT COUNT(*) FROM raw.alphavantage_equities").fetchone()[0]
        assert count == 2


class TestFetchAndStoreFundamentals:
    """Test fundamentals fetch and store."""

    @patch("quantview.data.ingest.AlphaVantageConnector")
    def test_fetch_and_store_fundamentals_success(self, mock_connector_class, mem_conn):
        """Test successful fundamentals fetch and store."""
        sample_data = pd.DataFrame(
            {
                "symbol": ["AAPL", "AAPL"],
                "date": pd.to_datetime(["2024-01-01", "2024-01-01"]).date,
                "metric": ["market_cap", "pe_ratio"],
                "value": [3000000000000.0, 28.5],
                "period": ["ttm", "ttm"],
            }
        )
        mock_connector = MagicMock()
        mock_connector_class.return_value.__enter__.return_value = mock_connector
        mock_connector.fetch_fundamentals.return_value = sample_data

        rows = fetch_and_store_fundamentals(mem_conn, ["AAPL"])

        assert rows == 2
        count = mem_conn.execute("SELECT COUNT(*) FROM raw.fundamentals").fetchone()[0]
        assert count == 2
        # Check source column was added
        source = mem_conn.execute("SELECT source FROM raw.fundamentals LIMIT 1").fetchone()[0]
        assert source == "alphavantage"


class TestProcessCorporateActions:
    """Test corporate action processing."""

    def test_process_corporate_actions(self, mem_conn):
        """Test detecting and logging corporate actions."""
        # Insert test data with split and dividend
        mem_conn.execute("""
            INSERT INTO raw.yahoo_equities (symbol, date, open, high, low, close, volume, adj_close, dividends, splits, source, ingest_ts)
            VALUES
                ('TEST_CA', '2024-01-15', 100, 105, 99, 102, 1000000, 102, 0.0, 2.0, 'yahoo', CURRENT_TIMESTAMP),
                ('TEST_CA', '2024-02-15', 50, 52, 49, 51, 1000000, 51, 0.50, 1.0, 'yahoo', CURRENT_TIMESTAMP),
                ('TEST_CA', '2024-03-15', 51, 53, 50, 52, 1000000, 52, 0.0, 1.0, 'yahoo', CURRENT_TIMESTAMP)
        """)

        count = process_corporate_actions(mem_conn, ["TEST_CA"], "2024-01-01", "2024-12-31")

        assert count == 2
        # Verify logged in corporate_actions_log
        logs = mem_conn.execute("""
            SELECT symbol, date, action, ratio, details
            FROM core.corporate_actions_log
            WHERE symbol = 'TEST_CA'
            ORDER BY date
        """).fetchall()
        assert len(logs) == 2
        assert logs[0][2] == "split"
        assert logs[0][3] == 2.0
        assert logs[1][2] == "dividend"
        assert logs[1][3] == 0.5


class TestRunDailyIngest:
    """Test daily EOD ingestion."""

    @patch("quantview.data.ingest.fetch_and_store_yahoo_equities")
    @patch("quantview.data.ingest.fetch_and_store_fred_rates")
    @patch("quantview.data.ingest.fetch_and_store_cboe_options")
    @patch("quantview.data.ingest.fetch_and_store_alphavantage_equities")
    @patch("quantview.data.ingest.fetch_and_store_fundamentals")
    @patch("quantview.data.ingest.process_corporate_actions")
    @patch("quantview.data.ingest.refresh_materialized_views")
    def test_run_daily_ingest(
        self,
        mock_refresh,
        mock_corp_actions,
        mock_fundamentals,
        mock_av,
        mock_cboe,
        mock_fred,
        mock_yahoo,
        mem_conn,
        monkeypatch,
    ):
        """Test daily ingest runs all steps."""
        monkeypatch.setenv("ALPHAVANTAGE_API_KEY", "test-key")
        mock_yahoo.return_value = 100
        mock_fred.return_value = 20
        mock_cboe.return_value = 50
        mock_av.return_value = 80
        mock_fundamentals.return_value = 30
        mock_corp_actions.return_value = 5

        stats = run_daily_ingest(mem_conn, date="2024-01-15")

        assert stats["date"] == "2024-01-15"
        assert stats["yahoo_rows"] == 100
        assert stats["fred_rows"] == 20
        assert stats["cboe_rows"] == 50
        assert stats["alphavantage_rows"] == 80
        assert stats["fundamentals_rows"] == 30
        assert stats["corporate_actions"] == 5
        assert stats["duration_seconds"] >= 0
        assert len(stats["errors"]) == 0

        # The 40 days before are fetched again: after a split Yahoo restates them
        mock_yahoo.assert_called_once()
        assert mock_yahoo.call_args.args[2:] == ("2023-12-06", "2024-01-15")
        mock_fred.assert_called_once()
        mock_cboe.assert_called_once()
        mock_av.assert_called_once()
        mock_fundamentals.assert_called_once()
        mock_corp_actions.assert_called_once()
        mock_refresh.assert_called_once()

    @patch("quantview.data.ingest.fetch_and_store_yahoo_equities")
    def test_run_daily_ingest_error_handling(self, mock_yahoo, mem_conn):
        """Test daily ingest error handling."""
        mock_yahoo.side_effect = Exception("API Error")

        with pytest.raises(Exception, match="API Error"):
            run_daily_ingest(mem_conn, date="2024-01-15")

    def test_stores_the_asked_date_and_the_days_before_it_once_per_symbol(self, price_conn):
        for _ in range(2):
            run_daily_ingest(price_conn, date="2024-03-05")

            bars = [
                ("2024-03-04", 100.0, 102.0, 99.0, 101.0, 100.5, 4100, 0.0, 0.0),
                ("2024-03-05", 101.0, 103.0, 100.0, 102.0, 101.5, 4200, 0.0, 4.0),
            ]
            stored = [(symbol, *bar) for symbol in ("AAPL", "MSFT") for bar in bars]
            assert _stored_prices(price_conn) == stored

    def test_leaves_out_a_symbol_without_prices(self, price_conn, monkeypatch):
        """The table refuses an empty price, and that must not cost the other symbols theirs."""
        monkeypatch.setattr(FakeTicker, "unpriced", {"MSFT"})

        run_daily_ingest(price_conn, date="2024-03-06")

        bar = ("2024-03-06", 102.0, 104.0, 101.0, 103.0, 103.0, 4300, 0.25, 0.0)
        assert _stored_prices(price_conn, "2024-03-06") == [("AAPL", *bar)]
        assert {row[0] for row in _stored_prices(price_conn)} == {"AAPL"}

    @pytest.mark.parametrize(
        ("day", "expected"),
        [
            ("2024-03-04", []),
            ("2024-03-05", [("split", 4.0)]),
            ("2024-03-06", [("split", 4.0), ("dividend", 0.25)]),
        ],
    )
    def test_records_a_real_corporate_action_once(self, price_conn, day, expected):
        for _ in range(2):
            run_daily_ingest(price_conn, date=day)

            for table in ("core.corporate_actions", "core.corporate_actions_log"):
                actions = price_conn.execute(
                    f"SELECT action, ratio FROM {table} WHERE symbol = 'AAPL' ORDER BY date"
                ).fetchall()
                assert actions == expected, table

    def test_a_later_source_that_stops_the_run_costs_no_corporate_action(
        self, price_conn, monkeypatch
    ):
        """They need only the prices, so they must not wait for a run in which every source works."""

        def stop(*args):
            raise RuntimeError("the rates cannot be stored")

        monkeypatch.setattr("quantview.data.ingest.fetch_and_store_fred_rates", stop)

        with pytest.raises(RuntimeError, match="the rates cannot be stored"):
            run_daily_ingest(price_conn, date="2024-03-05")

        logged = price_conn.execute(
            "SELECT symbol, action, ratio FROM core.corporate_actions_log ORDER BY symbol"
        ).fetchall()
        assert logged == [("AAPL", "split", 4.0), ("MSFT", "split", 4.0)]

    def test_logs_every_symbol_date_and_action(self, price_conn):
        """The look for an action that is already logged needs its symbol, its date and its kind."""
        for _ in range(2):
            for day in ("2024-03-05", "2024-03-06", "2024-03-07"):
                run_daily_ingest(price_conn, date=day)

        logged = price_conn.execute(
            "SELECT symbol, CAST(date AS VARCHAR), action, ratio FROM core.corporate_actions_log "
            "ORDER BY symbol, date, action"
        ).fetchall()
        actions = [
            ("2024-03-05", "split", 4.0),
            ("2024-03-06", "dividend", 0.25),
            ("2024-03-07", "dividend", 0.5),
            ("2024-03-07", "split", 2.0),
        ]
        assert logged == [(symbol, *action) for symbol in ("AAPL", "MSFT") for action in actions]


class TestRunIntradayIngest:
    """Test intraday ingestion."""

    # FakeTicker's 2024-03-07: the first two 5-minute bars, all four, and the official bar.
    two_bars = ("2024-03-07", 103.0, 106.0, 102.5, 105.0, 105.0, 1700, 0.5, 2.0)
    whole_day = ("2024-03-07", 103.0, 106.0, 101.0, 101.75, 101.75, 3000, 0.5, 2.0)
    official = ("2024-03-07", 103.0, 106.25, 100.75, 102.0, 102.0, 5000, 0.5, 2.0)

    @patch("quantview.data.ingest.YahooConnector")
    @patch("quantview.data.ingest.fetch_and_store_cboe_options")
    @patch("quantview.data.ingest.refresh_materialized_views")
    def test_run_intraday_ingest(self, mock_refresh, mock_cboe, mock_yahoo_class, mem_conn):
        """Test intraday ingest runs all steps."""
        mock_connector = MagicMock()
        mock_yahoo_class.return_value.__enter__.return_value = mock_connector
        mock_ticker = MagicMock()
        mock_connector._get_ticker.return_value = mock_ticker

        # Mock intraday history data - use "Datetime" column as yfinance returns for intraday
        mock_hist = pd.DataFrame(
            {
                "Datetime": pd.to_datetime(["2024-01-15 09:30:00", "2024-01-15 09:35:00"]),
                "Open": [100.0, 101.0],
                "High": [100.5, 101.5],
                "Low": [99.5, 100.5],
                "Close": [100.2, 101.2],
                "Volume": [10000, 12000],
                "Adj Close": [100.2, 101.2],
                "Dividends": [0.0, 0.0],
                "Stock Splits": [0.0, 0.0],
            }
        )
        mock_ticker.history.return_value = mock_hist

        mock_cboe.return_value = 50

        stats = run_intraday_ingest(mem_conn)

        assert "snapshot_time" in stats
        assert stats["symbols_processed"] > 0
        assert stats["yahoo_rows"] >= 0
        assert stats["cboe_rows"] == 50
        assert stats["duration_seconds"] > 0
        mock_cboe.assert_called_once()
        mock_refresh.assert_called_once()

    @pytest.mark.parametrize("time", ["09:50", "16:10"])
    def test_stores_the_day_so_far_as_one_daily_bar(self, price_conn, monkeypatch, time):
        """First open, highest high, lowest low, last close and the summed volume."""
        _set_clock(monkeypatch, f"2024-03-07 {time}")
        bars = FakeTicker.five_minute

        monkeypatch.setattr(FakeTicker, "five_minute", bars[:2])
        run_intraday_ingest(price_conn)
        assert _stored_prices(price_conn) == [("AAPL", *self.two_bars), ("MSFT", *self.two_bars)]

        monkeypatch.setattr(FakeTicker, "five_minute", bars)
        stats = run_intraday_ingest(price_conn)
        assert _stored_prices(price_conn) == [("AAPL", *self.whole_day), ("MSFT", *self.whole_day)]
        assert (stats["yahoo_rows"], stats["errors"]) == (2, [])

    def test_leaves_out_a_symbol_without_prices(self, price_conn, monkeypatch):
        """The table refuses an empty price, and that must not cost the other symbols theirs."""
        _set_clock(monkeypatch, "2024-03-07 09:50")
        monkeypatch.setattr(FakeTicker, "unpriced", {"MSFT"})

        run_intraday_ingest(price_conn)
        assert _stored_prices(price_conn) == [("AAPL", *self.whole_day)]

        monkeypatch.setattr(FakeTicker, "unpriced", {"AAPL", "MSFT"})
        assert run_intraday_ingest(price_conn)["yahoo_rows"] == 0

    def test_keeps_the_dividend_and_split_of_an_empty_first_bar(self, price_conn, monkeypatch):
        _set_clock(monkeypatch, "2024-03-07 09:50")
        bars = FakeTicker.five_minute
        late_start = pd.concat([_without_prices(bars[:1]), bars[1:]])
        monkeypatch.setattr(FakeTicker, "five_minute", late_start)

        run_intraday_ingest(price_conn)

        bar = ("2024-03-07", 104.0, 106.0, 101.0, 101.75, 101.75, 2000, 0.5, 2.0)
        assert _stored_prices(price_conn) == [("AAPL", *bar), ("MSFT", *bar)]

    @pytest.mark.parametrize(("daily_bars", "stored"), [(4, official), (3, whole_day)])
    def test_fills_in_a_missing_earlier_day(self, price_conn, monkeypatch, daily_bars, stored):
        """Until a day's first bar, Yahoo still answers with the bars of the day before.

        The official bar is stored then, or the 5-minute bars if Yahoo does not have it yet. The
        days before it are fetched as well: Yahoo may just have restated them all for a split.
        """
        _set_clock(monkeypatch, "2024-03-08 09:30")
        monkeypatch.setattr(FakeTicker, "daily", FakeTicker.daily[:daily_bars])

        stats = run_intraday_ingest(price_conn)

        last_day = _stored_prices(price_conn, "2024-03-07")
        assert last_day == [("AAPL", *stored), ("MSFT", *stored)]
        days = ["2024-03-04", "2024-03-05", "2024-03-06", "2024-03-07"]
        assert [row[1] for row in _stored_prices(price_conn)] == days * 2
        assert (stats["yahoo_rows"], stats["errors"]) == (2 + 2 * daily_bars, [])

    @pytest.mark.parametrize(("last_run", "stored"), [("15:55", official), ("16:00", two_bars)])
    def test_completes_an_earlier_day_that_was_last_written_before_its_close(
        self, price_conn, monkeypatch, last_run, stored
    ):
        bars = FakeTicker.five_minute
        monkeypatch.setattr(FakeTicker, "five_minute", bars[:2])
        _set_clock(monkeypatch, f"2024-03-07 {last_run}")
        run_intraday_ingest(price_conn)

        monkeypatch.setattr(FakeTicker, "five_minute", bars)
        _set_clock(monkeypatch, "2024-03-08 09:30")
        run_intraday_ingest(price_conn)

        last_day = _stored_prices(price_conn, "2024-03-07")
        assert last_day == [("AAPL", *stored), ("MSFT", *stored)]

    def test_does_not_replace_the_official_bar_of_an_earlier_day(self, price_conn, monkeypatch):
        """Even if the day's own runs stopped at noon: the daily job has written the row since."""
        _set_clock(monkeypatch, "2024-03-07 12:00")
        run_intraday_ingest(price_conn)
        run_daily_ingest(price_conn, date="2024-03-07")

        _set_clock(monkeypatch, "2024-03-08 09:30")
        assert run_intraday_ingest(price_conn)["yahoo_rows"] == 0

        last_day = _stored_prices(price_conn, "2024-03-07")
        assert last_day == [("AAPL", *self.official), ("MSFT", *self.official)]


class FakeFred:
    """fredapi.Fred with one made-up rate for the asked day, or NaN if FRED has none."""

    without_value: ClassVar[set[str]] = set()

    def __init__(self, api_key):
        pass

    def get_series(self, series_id, observation_start, observation_end):
        rate = float("nan") if series_id in self.without_value else 4.5
        return pd.Series({pd.Timestamp(observation_start): rate})


class TestClosedSources:
    """Both jobs over the whole default universe while CBOE and Alpha Vantage are closed."""

    @pytest.fixture(autouse=True)
    def sources(self, monkeypatch):
        """Yahoo and FRED answer, the other two refuse. Count the waiting instead of doing it."""
        self.keys = SimpleNamespace(fred_api_key="test-key", alphavantage_api_key="test-key")
        self.answers = {"cdn.cboe.com": 403, "www.alphavantage.co": 403}
        self.asked = []
        self.slept = []

        def get(session, url, **kwargs):
            host = url.split("/")[2]
            self.asked.append(host)
            answer = self.answers[host]
            response = requests.Response()
            response.status_code = answer if isinstance(answer, int) else 200
            response._content = json.dumps(answer).encode()
            return response

        monkeypatch.setattr("requests.Session.get", get)
        monkeypatch.setattr("time.sleep", self.slept.append)
        monkeypatch.setattr("quantview.data.connectors.yahoo.yf.Ticker", FakeTicker)
        monkeypatch.setattr("quantview.data.connectors.fred.Fred", FakeFred)
        monkeypatch.setattr("quantview.data.ingest.process_alerts", lambda conn: {})
        for source in ("fred", "alphavantage"):
            monkeypatch.setattr(
                f"quantview.data.connectors.{source}.get_settings", lambda: self.keys
            )
            monkeypatch.delenv(f"{source.upper()}_API_KEY", raising=False)

    @pytest.mark.parametrize(
        "refusal",
        [
            {"Error Message": "the parameter apikey is invalid or missing."},
            {"Information": "This is a premium endpoint."},
            {"Note": "Our standard API rate limit is 25 requests per day."},
            403,
        ],
        ids=["error", "information", "note", "403"],
    )
    def test_a_daily_run_asks_for_less_than_a_minute_of_waiting(self, mem_conn, refusal):
        self.answers["www.alphavantage.co"] = refusal

        stats = run_daily_ingest(mem_conn, date="2024-03-06")

        assert stats["yahoo_rows"] == 3 * stats["symbols_processed"] > 300
        assert sum(self.slept) < 60

    def test_a_5_minute_run_does_not_wait(self, mem_conn, caplog):
        caplog.set_level("WARNING")

        stats = run_intraday_ingest(mem_conn)

        # One bar of an earlier day for every symbol, and then the four daily ones up to it
        assert stats["yahoo_rows"] == 5 * stats["symbols_processed"] > 500
        assert self.asked == ["cdn.cboe.com"]
        assert self.slept == []
        assert len(caplog.messages) == 1
        assert caplog.messages[0].startswith("CBOE refused the options of ")

    def test_without_keys_a_daily_run_does_not_wait_and_leaves_alpha_vantage(
        self, mem_conn, caplog
    ):
        self.keys.fred_api_key = self.keys.alphavantage_api_key = ""
        caplog.set_level("INFO")

        stats = run_daily_ingest(mem_conn, date="2024-03-06")

        assert stats["yahoo_rows"] == 3 * stats["symbols_processed"] > 300
        assert self.asked == ["cdn.cboe.com"]
        assert self.slept == []
        assert [
            line
            for line in caplog.messages
            if "Alpha Vantage" in line or line.startswith("Fetching fundamentals")
        ] == ["No Alpha Vantage API key, skipping its equities and fundamentals"]

    def test_a_rate_without_a_value_does_not_stop_a_daily_run(self, mem_conn, monkeypatch):
        """The table refuses an empty rate, and FRED has none for a holiday."""
        monkeypatch.setattr(FakeFred, "without_value", {"DGS10"})

        stats = run_daily_ingest(mem_conn, date="2024-03-06")

        stored = mem_conn.execute("SELECT series_id FROM raw.fred_rates").fetchall()
        assert ("DGS10",) not in stored
        assert len(stored) == stats["fred_series_processed"] - 1 > 1


class TestScheduler:
    """Test scheduler configuration."""

    @patch("quantview.data.ingest.BlockingScheduler")
    def test_run_scheduler_configures_jobs(self, mock_scheduler_class):
        """Test that scheduler is configured with correct jobs."""
        mock_scheduler = MagicMock()
        mock_scheduler_class.return_value = mock_scheduler

        # We can't easily test the full scheduler.start() without blocking
        # But we can verify job configuration by checking add_job calls
        # This blocks, so the only thing being verified is that the scheduler is
        # built; the interrupt it raises on start is the expected exit.
        with contextlib.suppress(KeyboardInterrupt):
            run_scheduler()

        # Verify scheduler was created with ET timezone
        mock_scheduler_class.assert_called_once()
        call_kwargs = mock_scheduler_class.call_args.kwargs
        assert call_kwargs.get("timezone") is not None

    @patch("quantview.data.ingest.BlockingScheduler")
    def test_intraday_runs_every_five_minutes_from_the_open_to_the_close(
        self, mock_scheduler_class
    ):
        run_scheduler()
        triggers = {
            call.kwargs["id"]: call.kwargs["trigger"]
            for call in mock_scheduler_class.return_value.add_job.call_args_list
            if call.args == (run_intraday_ingest,)
        }

        friday_evening = datetime(2024, 3, 1, 19, 0, tzinfo=NEW_YORK)
        monday_open = datetime(2024, 3, 4, 9, 30, tzinfo=NEW_YORK)
        assert triggers["intraday_5min"].get_next_fire_time(None, friday_evening) == monday_open

        # All of Monday, over every intraday job: nothing early, nothing missing, nothing twice.
        runs = []
        for trigger in triggers.values():
            run = trigger.get_next_fire_time(None, friday_evening)
            while run < monday_open + timedelta(hours=12):
                runs.append(run)
                run = trigger.get_next_fire_time(run, run)
        assert sorted(runs) == [monday_open + timedelta(minutes=5 * n) for n in range(79)]


class TestIntegration:
    """Integration-style tests with real connectors (mocked at network level)."""

    @patch("quantview.data.connectors.yahoo.yf.Ticker")
    def test_full_yahoo_ingest_flow(self, mock_ticker_class, mem_conn):
        """Test full Yahoo ingest flow with mocked yfinance."""
        # Setup mock ticker
        mock_ticker = MagicMock()
        mock_ticker_class.return_value = mock_ticker

        mock_hist = pd.DataFrame(
            {
                "Date": pd.to_datetime(["2024-01-15"]),
                "Open": [150.0],
                "High": [152.0],
                "Low": [149.0],
                "Close": [151.0],
                "Volume": [50000000],
                "Adj Close": [151.0],
                "Dividends": [0.0],
                "Stock Splits": [0.0],
            }
        )
        mock_ticker.history.return_value = mock_hist

        # Run daily ingest with just Yahoo
        with (
            patch("quantview.data.ingest.fetch_and_store_fred_rates") as mock_fred,
            patch("quantview.data.ingest.fetch_and_store_cboe_options") as mock_cboe,
            patch("quantview.data.ingest.fetch_and_store_alphavantage_equities") as mock_av,
            patch("quantview.data.ingest.fetch_and_store_fundamentals") as mock_fund,
            patch("quantview.data.ingest.process_corporate_actions") as mock_ca,
            patch("quantview.data.ingest.refresh_materialized_views") as mock_refresh,
        ):
            mock_fred.return_value = 0
            mock_cboe.return_value = 0
            mock_av.return_value = 0
            mock_fund.return_value = 0
            mock_ca.return_value = 0

            stats = run_daily_ingest(mem_conn, date="2024-01-15")

            assert stats["yahoo_rows"] > 0
            # The daily run must refresh the materialised views once ingestion
            # finishes; the mock was previously created and never asserted on.
            mock_refresh.assert_called_once()
            # Verify data in raw table
            count = mem_conn.execute(
                "SELECT COUNT(*) FROM raw.yahoo_equities WHERE date = '2024-01-15'"
            ).fetchone()[0]
            assert count > 0

    def test_idempotent_daily_rerun(self, mem_conn):
        """Test that running daily ingest twice for same date doesn't duplicate."""
        with (
            patch("quantview.data.connectors.yahoo.yf.Ticker") as mock_ticker_class,
            patch("quantview.data.ingest.fetch_and_store_fred_rates") as mock_fred,
            patch("quantview.data.ingest.fetch_and_store_cboe_options") as mock_cboe,
            patch("quantview.data.ingest.fetch_and_store_alphavantage_equities") as mock_av,
            patch("quantview.data.ingest.fetch_and_store_fundamentals") as mock_fund,
            patch("quantview.data.ingest.process_corporate_actions") as mock_ca,
            patch("quantview.data.ingest.refresh_materialized_views") as mock_refresh,
        ):
            mock_ticker = MagicMock()
            mock_ticker_class.return_value = mock_ticker
            mock_hist = pd.DataFrame(
                {
                    "Date": pd.to_datetime(["2024-01-15"]),
                    "Open": [150.0],
                    "High": [152.0],
                    "Low": [149.0],
                    "Close": [151.0],
                    "Volume": [50000000],
                    "Adj Close": [151.0],
                    "Dividends": [0.0],
                    "Stock Splits": [0.0],
                }
            )
            mock_ticker.history.return_value = mock_hist

            mock_fred.return_value = 0
            mock_cboe.return_value = 0
            mock_av.return_value = 0
            mock_fund.return_value = 0
            mock_ca.return_value = 0

            # Both runs must refresh the views, so idempotency is not achieved by
            # skipping the refresh on the second pass.
            stats1 = run_daily_ingest(mem_conn, date="2024-01-15")
            assert mock_refresh.call_count == 1
            count1 = mem_conn.execute(
                "SELECT COUNT(*) FROM raw.yahoo_equities WHERE date = '2024-01-15'"
            ).fetchone()[0]

            # Run second time (simulate re-run)
            stats2 = run_daily_ingest(mem_conn, date="2024-01-15")
            count2 = mem_conn.execute(
                "SELECT COUNT(*) FROM raw.yahoo_equities WHERE date = '2024-01-15'"
            ).fetchone()[0]

            # Should not duplicate
            assert count1 == count2
            assert stats1["yahoo_rows"] == stats2["yahoo_rows"]
            assert mock_refresh.call_count == 2


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
