"""Tests for threshold alerting: evaluation, de-duplication, persistence, delivery."""

import json
import socketserver
import threading
from datetime import date, datetime, time, timedelta
from zoneinfo import ZoneInfo

import duckdb
import pandas as pd
import pytest

from quantview.config import AlertThresholdsConfig, EmailSMTPConfig, Settings
from quantview.data import alerts as al
from quantview.data.ingest import (
    init_schema,
    insert_idempotent,
    run_daily_ingest,
    run_intraday_ingest,
)
from quantview.data.schema import get_raw_ddl
from quantview.data.universe import create_corporate_actions_log

NEW_YORK = ZoneInfo("America/New_York")


class _Handler(socketserver.StreamRequestHandler):
    """Just enough SMTP to accept one or more messages (no STARTTLS, no AUTH)."""

    def _send(self, line: str) -> None:
        self.wfile.write(line.encode() + b"\r\n")

    def handle(self) -> None:
        server: FakeSMTP = self.server  # type: ignore[assignment]
        self._send("220 fake ESMTP")
        data_mode = False
        lines: list[str] = []
        mail_from, rcpts = "", []
        while True:
            raw = self.rfile.readline()
            if not raw:
                return
            line = raw.decode().rstrip("\r\n")
            if data_mode:
                if line == ".":
                    data_mode = False
                    server.messages.append(
                        {"from": mail_from, "to": list(rcpts), "data": "\n".join(lines)}
                    )
                    self._send("250 queued")
                else:
                    lines.append(line)
                continue
            cmd = line.upper()
            if cmd.startswith("EHLO"):
                self._send("250 fake")
            elif cmd.startswith("MAIL FROM:"):
                mail_from, rcpts = line[10:].strip("<> "), []
                self._send("250 ok")
            elif cmd.startswith("RCPT TO:"):
                rcpts.append(line[8:].strip("<> "))
                self._send("250 ok")
            elif cmd == "DATA":
                data_mode, lines = True, []
                self._send("354 go")
            elif cmd == "QUIT":
                self._send("221 bye")
                return
            else:
                self._send("250 ok")


class FakeSMTP(socketserver.ThreadingTCPServer):
    allow_reuse_address = True
    daemon_threads = True

    def __init__(self) -> None:
        super().__init__(("127.0.0.1", 0), _Handler)
        self.messages: list[dict] = []


@pytest.fixture
def smtp_server():
    server = FakeSMTP()
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield server
    server.shutdown()
    server.server_close()


@pytest.fixture
def conn():
    c = duckdb.connect(":memory:")
    init_schema(c, force=True)
    yield c
    c.close()


def make_settings(port: int = 0, configured: bool = True, **thr) -> Settings:
    smtp = EmailSMTPConfig(
        host="127.0.0.1",
        port=port,
        from_address="qv@example.test" if configured else "",
        to_addresses=["a@example.test", "b@example.test"] if configured else [],
        use_tls=False,
    )
    thresholds = AlertThresholdsConfig(
        **{"price_change_pct": 2.0, "volume_spike_ratio": 3.0, **thr}
    )
    return Settings(email_smtp=smtp, alert_thresholds=thresholds)


def add_bars(
    conn,
    symbol: str,
    closes: list[float],
    volumes: list[int],
    start=date(2024, 1, 1),
    splits: float | list[float] = 1.0,
    written: list[datetime] | None = None,
):
    """Store one bar a day. They are written now, unless ``written`` says when."""
    n = len(closes)
    df = pd.DataFrame(
        {
            "symbol": symbol,
            "date": [start + timedelta(days=i) for i in range(n)],
            "open": closes,
            "high": closes,
            "low": closes,
            "close": closes,
            "volume": volumes,
            "adj_close": closes,
            "dividends": 0.0,
            "splits": splits,
        }
    )
    if written is not None:
        df["ingest_ts"] = written
    insert_idempotent(conn, "raw.yahoo_equities", df, ["symbol", "date"])


def flat(n=10, price=100.0, vol=1000):
    return [price] * n, [vol] * n


class TestEvaluation:
    def test_price_move_above_threshold_fires(self, conn):
        c, v = flat()
        add_bars(conn, "AAPL", [*c, 103.0], [*v, 1000])
        found = al.evaluate_thresholds(conn, make_settings())
        assert [(a.symbol, a.alert_type) for a in found] == [("AAPL", "price_change")]
        assert found[0].metadata["value"] == pytest.approx(3.0)
        assert found[0].severity == "warning"

    def test_downward_move_and_critical_severity(self, conn):
        c, v = flat()
        add_bars(conn, "AAPL", [*c, 95.0], [*v, 1000])
        (a,) = al.evaluate_thresholds(conn, make_settings())
        assert a.metadata["value"] == pytest.approx(-5.0)
        assert a.severity == "critical"

    def test_move_below_threshold_does_not_fire(self, conn):
        c, v = flat()
        add_bars(conn, "AAPL", [*c, 101.0], [*v, 1000])
        assert al.evaluate_thresholds(conn, make_settings()) == []

    def test_volume_spike_fires(self, conn):
        c, v = flat()
        add_bars(conn, "MSFT", [*c, 100.0], [*v, 4000])
        (a,) = al.evaluate_thresholds(conn, make_settings())
        assert a.alert_type == "volume_spike"
        assert a.metadata["value"] == pytest.approx(4.0)

    def test_volume_needs_enough_history(self, conn):
        add_bars(conn, "NEW", [100.0, 100.0, 100.0], [1000, 1000, 9000])
        assert al.evaluate_thresholds(conn, make_settings()) == []

    def test_disabled_thresholds_are_not_evaluated(self, conn):
        c, v = flat()
        add_bars(conn, "AAPL", [*c, 150.0], [*v, 9000])
        assert al.evaluate_thresholds(conn, make_settings(price_change_pct=0)) != []
        only = al.evaluate_thresholds(conn, make_settings(price_change_pct=0))
        assert {a.alert_type for a in only} == {"volume_spike"}
        assert (
            al.evaluate_thresholds(conn, make_settings(price_change_pct=0, volume_spike_ratio=-1))
            == []
        )

    def test_sustained_breach_fires_once_and_rearms_after_reset(self, conn):
        c, v = flat()
        # Day 11 breaches, day 12 still breaches (no new alert), 13 resets, 14 breaches again.
        series = [*c, 103.0, 106.0, 106.0, 110.0]
        add_bars(conn, "AAPL", series[:11], [*v, 1000])
        assert len(al.evaluate_thresholds(conn, make_settings())) == 1
        add_bars(conn, "AAPL", series[:12], [*v, 1000, 1000])
        assert al.evaluate_thresholds(conn, make_settings()) == []
        add_bars(conn, "AAPL", series[:13], v + [1000] * 3)
        assert al.evaluate_thresholds(conn, make_settings()) == []
        add_bars(conn, "AAPL", series, v + [1000] * 4)
        assert len(al.evaluate_thresholds(conn, make_settings())) == 1

    def test_zero_prior_close_is_ignored(self):
        assert al._price_change_pct([0.0, 5.0], 1) is None
        assert al._volume_ratio([0.0] * 6 + [5.0], 6) is None


def at(day: int, hour: int = 16) -> datetime:
    """New York time on the given day of the bars, counted from 0."""
    return datetime.combine(date(2024, 1, 1 + day), time(hour), NEW_YORK)


@pytest.fixture
def price_table():
    """The raw tables alone, which take a fraction of the time of the whole schema."""
    c = duckdb.connect(":memory:")
    for ddl in get_raw_ddl():
        c.execute(ddl)
    yield c
    c.close()


class TestSplits:
    """A split changes the price and the share count, not the value: that is no move.

    Yahoo restates the days before a split from the split day on, but a stored day keeps the
    prices it was last written with. ``splits`` is 0.0 on a day without one, as Yahoo has it.
    """

    @pytest.fixture
    def conn(self, price_table):
        return price_table

    @staticmethod
    def changes(conn, **thr):
        """Every price change of the latest bar, however small, unless ``thr`` says otherwise."""
        found = al.evaluate_thresholds(conn, make_settings(**{"price_change_pct": 1e-9, **thr}))
        return [a.metadata["value"] for a in found if a.alert_type == "price_change"]

    def test_split_day_gives_the_real_move(self, conn):
        """Apple's 4-for-1 split of 2020-08-31."""
        add_bars(
            conn, "AAPL", [499.23, 129.04], [1000, 4000], splits=[0.0, 4.0], written=[at(0), at(1)]
        )
        assert self.changes(conn) == [pytest.approx(3.39, abs=0.005)]

    def test_split_day_alone_does_not_fire(self, conn):
        c, v = flat(10, 400.0)
        days = [at(i) for i in range(11)]
        add_bars(conn, "AAPL", [*c, 101.0], [*v, 4000], splits=[0.0] * 10 + [4.0], written=days)
        assert al.evaluate_thresholds(conn, make_settings()) == []

    def test_reverse_split_does_not_fire(self, conn):
        c, v = flat(10, 10.0)
        days = [at(i) for i in range(11)]
        add_bars(conn, "GE", [*c, 80.8], [*v, 125], splits=[0.0] * 10 + [0.125], written=days)
        assert al.evaluate_thresholds(conn, make_settings()) == []

    def test_day_before_is_already_restated(self, conn):
        """Three days that each rose 1%. Only the first still has its price from before the split."""
        closes, splits = [505.0, 127.51, 128.79], [0.0, 0.0, 4.0]
        written = [at(0), at(2), at(2)]
        add_bars(conn, "AAPL", closes, [1000, 4000, 4000], splits=splits, written=written)
        assert al.evaluate_thresholds(conn, make_settings()) == []
        # Rounded to cents the rises are 0.998% and 1.004%, so a threshold of 1% is new today.
        assert self.changes(conn, price_change_pct=1.0) == [pytest.approx(1.004, abs=0.0005)]

    @pytest.mark.parametrize("restated", [0, 1, 2])
    @pytest.mark.parametrize(
        ("ratio", "move"),
        [
            (4.0, 5.0),
            (4.0, -5.0),
            (0.125, -20.0),
            (2.0, -30.0),
            (1.5, -20.0),  # Would be +20% with the split taken out twice
            (1.05, -2.6),  # +2.3%
            (1.046, -5.0),  # -0.6%
            (1.04, 2.46),  # General Electric's spin-off of 2019-02-26
            (0.9535, -6.46),  # Honeywell's of 2026-06-29
        ],
    )
    def test_real_move_on_a_split_day_fires(self, conn, ratio, move, restated):
        """With none, one or both of the days before restated, and however small the ratio is."""
        closes, written = [100.0, 101.0, 101.0 * (1 + move / 100)], [at(0), at(1), at(2)]
        for i in range(2 - restated, 2):
            written[i] = at(2, 18)
        for i in range(2 - restated):
            closes[i] *= ratio
        add_bars(conn, "X", closes, [1000] * 3, splits=[0.0, 0.0, ratio], written=written)
        assert self.changes(conn, price_change_pct=2.0) == [pytest.approx(move)]

    def test_real_move_on_the_day_after_a_split_fires(self, conn):
        """The split day itself was no breach, so it must not keep the next day's alert back."""
        written = [at(0), at(1), at(2)]
        closes, splits = [400.0, 101.0, 106.05], [0.0, 4.0, 0.0]
        add_bars(conn, "AAPL", closes, [1000] * 3, splits=splits, written=written)
        assert self.changes(conn, price_change_pct=2.0) == [pytest.approx(5.0)]

    @pytest.mark.parametrize("time_zone", ["UTC", "Asia/Tokyo", "America/Los_Angeles"])
    def test_the_day_of_writing_is_the_one_in_new_york(self, conn, time_zone):
        """The table has local times: the evening before the split is the split day in Tokyo."""
        conn.execute(f"SET TimeZone = '{time_zone}'")
        written = [at(0, 21), at(1, 21), at(2, 1)]
        closes, splits = [105.0, 105.0, 95.0], [0.0, 0.0, 1.05]
        add_bars(conn, "X", closes, [1000] * 3, splits=splits, written=written)
        assert self.changes(conn, price_change_pct=2.0) == [pytest.approx(-5.0)]

    @pytest.mark.parametrize(("ratio", "move"), [(4.0, 3.0), (2.0, 10.0), (2.0, -10.0), (0.1, 5.0)])
    def test_yahoo_is_late_with_the_restatement(self, conn, ratio, move):
        """The day before was written again on the split day, but still with its old price."""
        closes, written = [100.0 * ratio, 100.0 * ratio, 100.0 + move], [at(0), at(2), at(2)]
        add_bars(conn, "X", closes, [1000] * 3, splits=[0.0, 0.0, ratio], written=written)
        assert self.changes(conn) == [pytest.approx(move)]

    @pytest.mark.parametrize("ratio", [4.0, 0.125])
    def test_yahoo_is_early_with_the_restatement(self, conn, ratio):
        """The evening before the split, Yahoo had the day in the new shares already."""
        closes, written = [100.0 * ratio, 100.0, 103.0], [at(0), at(1, 23), at(2)]
        add_bars(conn, "X", closes, [1000] * 3, splits=[0.0, 0.0, ratio], written=written)
        assert self.changes(conn) == [pytest.approx(3.0)]

    def test_volume_is_compared_in_the_same_shares(self, conn):
        """Nine days of 1000 old shares and one restated day of 4000 new ones are all the same."""
        closes, splits = [400.0] * 9 + [100.0, 100.0], [0.0] * 10 + [4.0]
        written = [at(i) for i in range(9)] + [at(10), at(10)]
        volumes = [1000] * 9 + [4000, 16000]
        add_bars(conn, "AAPL", closes, volumes, splits=splits, written=written)
        (a,) = al.evaluate_thresholds(conn, make_settings())
        assert a.alert_type == "volume_spike"
        assert a.metadata["value"] == pytest.approx(4.0)

    def test_volume_spike_on_a_reverse_split_day_fires(self, conn):
        c, v = flat(10, 10.0)
        days = [at(i) for i in range(11)]
        add_bars(conn, "GE", [*c, 80.0], [*v, 500], splits=[0.0] * 10 + [0.125], written=days)
        (a,) = al.evaluate_thresholds(conn, make_settings())
        assert a.alert_type == "volume_spike"
        assert a.metadata["value"] == pytest.approx(4.0)

    @pytest.mark.parametrize("when_is_known", [True, False])
    @pytest.mark.parametrize(("first", "second"), [(2.0, 3.0), (3.0, 0.1)])
    def test_two_splits_close_together(self, conn, first, second, when_is_known):
        """Days from before both, from between the two (one restated for the first), and after."""
        both = first * second
        closes = [100.0 * both] * 5 + [100.0 * second] * 3 + [100.0]
        volumes = [60000 / both] * 5 + [60000 / second] * 3 + [240000]
        splits = [0.0] * 6 + [first, 0.0, second]
        written = [at(i) for i in range(9)] if when_is_known else None
        if written:
            written[5] = at(6)
        add_bars(conn, "X", closes, volumes, splits=splits, written=written)
        (a,) = al.evaluate_thresholds(conn, make_settings())
        assert a.alert_type == "volume_spike"
        assert a.metadata["value"] == pytest.approx(4.0)

    @pytest.mark.parametrize("no_split", [0.0, 1.0, None])
    def test_days_without_a_split_are_compared_as_stored(self, conn, no_split):
        """Even a fall that looks like a 2-for-1 split."""
        c, v = flat()
        add_bars(conn, "AAPL", [*c, 50.0], [*v, 4000], splits=[no_split] * 11)
        found = al.evaluate_thresholds(conn, make_settings())
        assert [a.metadata["value"] for a in found] == [-50.0, 4.0]

    @pytest.mark.parametrize("when_is_known", [True, False])
    def test_zero_close_before_a_split_does_not_hide_the_days_before_it(self, conn, when_is_known):
        """A quiet split day: their volume still has to be counted in the new shares."""
        closes, splits = [400.0] * 9 + [0.0, 100.0], [0.0] * 10 + [4.0]
        written = [at(i) for i in range(11)] if when_is_known else None
        add_bars(conn, "AAPL", closes, [1000] * 10 + [4000], splits=splits, written=written)
        assert al.evaluate_thresholds(conn, make_settings()) == []


class SplitTicker:
    """yfinance.Ticker around a split on a Wednesday, whose move is ``split_day_move``.

    On every other day the close moves by 1%. From the split day on, the days before it are
    restated. Until a day's first bar, a request for 5-minute bars gets the last session.
    """

    days = pd.bdate_range("2024-05-20", "2024-06-28")
    split_day = pd.Timestamp("2024-06-26")
    ratio, split_day_move = 4.0, 1.0
    now = pd.Timestamp("2024-06-20")

    def __init__(self, symbol):
        pass

    def history(self, start=None, end=None, interval="1d", **kwargs):
        opened = [day for day in self.days if day + pd.Timedelta("9h30min") < self.now]
        if interval == "5m":
            times = [opened[-1] + pd.Timedelta(t) for t in ("9h30min", "15h50min")]
            times = [t for t in times if t < self.now]
        else:
            times = [day for day in opened if pd.Timestamp(start) <= day < pd.Timestamp(end)]
        bars = [self._bar(t, len(times) if interval == "5m" else 1) for t in times]
        prices = ["Open", "High", "Low", "Close", "Adj Close"]
        return pd.DataFrame(
            [[close] * 5 + [volume, 0.0, split] for close, volume, split in bars],
            columns=[*prices, "Volume", "Dividends", "Stock Splits"],
            index=pd.DatetimeIndex(times, name="Date").tz_localize(NEW_YORK),
        )

    def _bar(self, start, bars_a_day):
        day = start.normalize()
        close = 100.0 if self.days.get_loc(day) % 2 else 101.0
        if day >= self.split_day:
            before = self.days.get_loc(self.split_day) - 1
            close = 100.0 if before % 2 else 101.0
            close *= 1 + self.split_day_move / 100
            if (day - self.split_day).days % 2:
                close *= 1.01
        old_shares = day < self.split_day and self.now < self.split_day
        ratio = self.ratio if old_shares else 1.0
        split = self.ratio if day == self.split_day and start.minute in (0, 30) else 0.0
        return close * ratio, round(60000 / ratio / bars_a_day), split


class TestSplitThroughTheJobs:
    """The real jobs, evening by evening, from the week before a split on a Wednesday."""

    @pytest.fixture
    def alerts_of(self, price_table, monkeypatch):
        """Run the jobs at these times of every working day and return the alerts' dates and values."""
        found = []

        class Clock(datetime):
            @classmethod
            def now(cls, tz=None):
                return SplitTicker.now.to_pydatetime().replace(tzinfo=NEW_YORK)

        def process(conn):
            # The daily job lets the database stamp its rows, and that has the real time
            conn.execute(
                "UPDATE raw.yahoo_equities SET ingest_ts = $now WHERE ingest_ts > $now",
                {"now": Clock.now()},
            )
            for alert in al.store_alerts(conn, al.evaluate_thresholds(conn, make_settings())):
                found.append((alert.metadata["bar_date"], round(alert.metadata["value"], 2)))
            return {}

        create_corporate_actions_log(price_table)
        monkeypatch.setattr("quantview.data.connectors.yahoo.yf.Ticker", SplitTicker)
        monkeypatch.setattr("quantview.data.ingest.datetime", Clock)
        monkeypatch.setattr("quantview.data.ingest.get_active_symbols", lambda conn: ["X"])
        monkeypatch.setattr("quantview.data.ingest.process_alerts", process)
        for source in ("fred_rates", "cboe_options", "alphavantage_equities", "fundamentals"):
            monkeypatch.setattr(f"quantview.data.ingest.fetch_and_store_{source}", lambda *a: 0)

        def run(times):
            for day in pd.bdate_range("2024-06-20", "2024-06-28"):
                for time_of_day in times:
                    monkeypatch.setattr(SplitTicker, "now", day + pd.Timedelta(time_of_day))
                    job = run_daily_ingest if time_of_day == "18h" else run_intraday_ingest
                    job(price_table)
            return found

        return run

    @pytest.mark.parametrize("ratio", [4.0, 1.046, 0.125])
    @pytest.mark.parametrize(
        "times",
        [
            ["18h"],
            ["9h35min", "15h55min", "16h"],
            ["9h30min", "9h35min", "15h55min", "16h", "18h"],
            ["9h30min", "15h55min", "18h"],
        ],
        ids=["daily job alone", "intraday job alone", "scheduler", "scheduler without 16:00"],
    )
    def test_only_a_real_move_fires(self, alerts_of, monkeypatch, times, ratio):
        """The last one completes Tuesday on Wednesday, when Yahoo has restated it already."""
        monkeypatch.setattr(SplitTicker, "ratio", ratio)
        assert alerts_of(times) == []

    @pytest.mark.parametrize("ratio", [4.0, 1.046, 0.125])
    @pytest.mark.parametrize("times", [["18h"], ["9h30min", "9h35min", "15h55min", "16h", "18h"]])
    def test_a_real_move_on_the_split_day_fires_once(self, alerts_of, monkeypatch, times, ratio):
        monkeypatch.setattr(SplitTicker, "ratio", ratio)
        monkeypatch.setattr(SplitTicker, "split_day_move", -5.0)
        assert alerts_of(times) == [("2024-06-26", -5.0)]


class TestPersistence:
    def test_store_writes_rows_and_is_idempotent_per_bar(self, conn):
        c, v = flat()
        add_bars(conn, "AAPL", [*c, 103.0], [*v, 5000])
        cands = al.evaluate_thresholds(conn, make_settings())
        assert len(cands) == 2
        stored = al.store_alerts(conn, cands)
        assert [s.id for s in stored] == [1, 2]
        rows = conn.execute(
            "SELECT symbol, alert_type, severity, acknowledged, "
            "json_extract_string(metadata,'$.bar_date') FROM alerts ORDER BY id"
        ).fetchall()
        assert rows == [
            ("AAPL", "price_change", "warning", False, "2024-01-11"),
            ("AAPL", "volume_spike", "warning", False, "2024-01-11"),
        ]
        # Evaluating and storing the same data again adds nothing.
        assert al.store_alerts(conn, al.evaluate_thresholds(conn, make_settings())) == []
        assert conn.execute("SELECT count(*) FROM alerts").fetchone()[0] == 2

    def test_alerts_table_is_created_on_demand(self):
        c = duckdb.connect(":memory:")
        al.create_alerts_table(c)
        al.create_alerts_table(c)  # idempotent
        assert c.execute("SELECT count(*) FROM alerts").fetchone()[0] == 0


class TestDelivery:
    def _fire(self, conn):
        c, v = flat()
        add_bars(conn, "AAPL", [*c, 103.0], [*v, 5000])
        return al.store_alerts(conn, al.evaluate_thresholds(conn, make_settings()))

    def _delivery(self, conn):
        return [
            json.loads(m)["delivery"]
            for (m,) in conn.execute("SELECT metadata FROM alerts ORDER BY id").fetchall()
        ]

    def test_one_email_per_batch_over_smtp(self, conn, smtp_server):
        stored = self._fire(conn)
        settings = make_settings(smtp_server.server_address[1])
        assert al.deliver_alerts(conn, stored, settings) == "sent"
        (msg,) = smtp_server.messages
        assert msg["from"] == "qv@example.test"
        assert msg["to"] == ["a@example.test", "b@example.test"]
        assert "Subject: [QuantView] 2 alerts" in msg["data"]
        assert "AAPL moved +3.00%" in msg["data"]
        assert "volume was 5.0x" in msg["data"]
        assert [d["status"] for d in self._delivery(conn)] == ["sent", "sent"]

    def test_connection_failure_is_recorded_not_raised(self, conn):
        stored = self._fire(conn)
        # Port 1 on loopback refuses connections.
        assert al.deliver_alerts(conn, stored, make_settings(1)) == "failed"
        deliveries = self._delivery(conn)
        assert all(d["status"] == "failed" and d["error"] for d in deliveries)

    def test_starttls_unsupported_by_server_is_recorded(self, conn, smtp_server):
        stored = self._fire(conn)
        settings = make_settings(smtp_server.server_address[1])
        settings.email_smtp.use_tls = True
        assert al.deliver_alerts(conn, stored, settings) == "failed"
        assert smtp_server.messages == []
        assert "SMTP" in self._delivery(conn)[0]["error"]

    def test_unconfigured_smtp_is_skipped(self, conn):
        stored = self._fire(conn)
        assert al.deliver_alerts(conn, stored, make_settings(25, configured=False)) == "skipped"
        assert self._delivery(conn)[0]["status"] == "skipped"

    def test_nothing_to_deliver(self, conn):
        assert al.deliver_alerts(conn, [], make_settings()) == "skipped"

    def test_login_failure_is_recorded(self, conn, smtp_server):
        stored = self._fire(conn)
        settings = make_settings(smtp_server.server_address[1])
        settings.email_smtp.username = "user"  # fake server has no AUTH
        assert al.deliver_alerts(conn, stored, settings) == "failed"

    def test_status_update_failure_is_logged_not_raised(self, smtp_server):
        class Broken:
            def execute(self, *a, **k):
                raise RuntimeError("db gone")

        a = al.AlertCandidate("X", "price_change", "warning", "m", {"bar_date": "d"}, id=1)
        settings = make_settings(smtp_server.server_address[1])
        assert al.deliver_alerts(Broken(), [a], settings) == "sent"  # type: ignore[arg-type]


class TestProcessAndIngest:
    def test_process_alerts_end_to_end_then_quiet(self, conn, smtp_server):
        c, v = flat()
        add_bars(conn, "AAPL", [*c, 103.0], [*v, 1000])
        settings = make_settings(smtp_server.server_address[1])
        first = al.process_alerts(conn, settings)
        assert first == {"fired": 1, "delivery": "sent", "error": None}
        second = al.process_alerts(conn, settings)
        assert second["fired"] == 0
        assert len(smtp_server.messages) == 1

    def test_process_alerts_swallows_errors(self):
        broken = duckdb.connect(":memory:")  # no raw.yahoo_equities table
        out = al.process_alerts(broken, make_settings())
        assert out["fired"] == 0 and out["error"]

    def test_ingest_reports_alert_summary(self, conn, monkeypatch):
        seen = []
        monkeypatch.setattr(
            "quantview.data.ingest.process_alerts", lambda c: seen.append(c) or {"fired": 0}
        )
        monkeypatch.setattr("quantview.data.ingest.get_active_symbols", lambda c: [])
        monkeypatch.setattr("quantview.data.ingest.fetch_and_store_cboe_options", lambda *a: 0)
        stats = run_intraday_ingest(conn)
        assert seen == [conn]
        assert stats["alerts"] == {"fired": 0}
