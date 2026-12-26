import numpy as np
import pandas as pd

from customer_segmentation import build_rfm, clean, summarize


def row(invoice, code, qty, price, customer, date):
    return {
        "InvoiceNo": invoice, "StockCode": code, "Quantity": qty, "UnitPrice": price,
        "CustomerID": customer, "InvoiceDate": pd.Timestamp(date),
    }


SALES = pd.DataFrame([
    row("1", "10001", 2, 5.0, 1.0, "2011-01-01 10:00"),
    row("1", "10002A", 1, 3.0, 1.0, "2011-01-01 10:00"),
    row("2", "10001", 1, 5.0, 1.0, "2011-01-09 23:00"),
    row("3", "10001", 4, 5.0, 2.0, "2011-01-10 01:00"),
    row("3", "10001", 4, 5.0, 2.0, "2011-01-10 01:00"),  # duplicate
    row("C4", "10001", -4, 5.0, 2.0, "2011-01-10 02:00"),  # cancellation
    row("5", "POST", 1, 18.0, 2.0, "2011-01-10 03:00"),  # postage
    row("6", "10001", 1, 0.0, 2.0, "2011-01-10 04:00"),  # free item
    row("7", "10001", 1, 5.0, np.nan, "2011-01-10 05:00"),  # unknown customer
])


def test_clean_keeps_only_real_sales():
    assert clean(SALES)["InvoiceNo"].tolist() == ["1", "1", "2", "3"]


def test_rfm_values():
    rfm = build_rfm(clean(SALES))
    assert rfm.loc[1].tolist() == [2, 2, 18.0]
    assert rfm.loc[2].tolist() == [1, 1, 20.0]


def test_summary_is_ordered_and_shares_sum_to_one():
    rfm = build_rfm(clean(SALES))
    summary = summarize(rfm, np.array([0, 1]))
    assert summary["median_revenue"].is_monotonic_decreasing
    assert np.isclose(summary["revenue_share"].sum(), 1)
