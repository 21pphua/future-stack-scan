"""The scan's headline price date must describe the book, not its earliest-updating symbols."""

from fsscan.scan import _price_dates


def test_a_few_fresh_symbols_do_not_set_the_headline_date():
    # the 2026-12-16 shape: 6 rows newer, 2,328 a day behind
    dates = ["2026-12-14"] * 2328 + ["2026-12-15"] * 6
    got = _price_dates(dates)
    assert got["price_date"] == "2026-12-14"        # not the max
    assert got["price_date_newest"] == "2026-12-15"
    assert got["price_rows_behind"] == 0


def test_it_counts_rows_behind_the_headline():
    got = _price_dates(["2026-12-10", "2026-12-14", "2026-12-15", "2026-12-15"])
    assert got["price_date"] == "2026-12-15"
    assert got["price_rows_behind"] == 2
    assert got["price_date_oldest"] == "2026-12-10"


def test_empty_and_dirty_input_do_not_raise():
    assert _price_dates([])["price_date"] is None
    assert _price_dates([None, float("nan")])["price_date"] is None
    assert _price_dates([None, "2026-12-15"])["price_date"] == "2026-12-15"
