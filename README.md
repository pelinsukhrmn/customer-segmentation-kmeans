# Customer Segmentation (RFM + KMeans)

Groups the customers of a real online shop by how recently they bought, how often they buy and
how much they spend.

**Main result:** 16% of the customers bring in 64% of the revenue.

![Segments](images/segments.png)

| Segment | Customers | Share of revenue | Days since last order | Orders | Revenue |
|---|---|---|---|---|---|
| 1. Best customers | 699 (16%) | 64% | 9 | 10 | £3,683 |
| 2. Valuable, cooling down | 1,159 (27%) | 24% | 53 | 4 | £1,359 |
| 3. Recent, still small | 878 (20%) | 5% | 19 | 2 | £440 |
| 4. Inactive | 1,598 (37%) | 6% | 182 | 1 | £300 |

The last three columns are medians per customer. Segment 2 is the most useful one to act on:
these customers have spent real money before and are drifting away.

## Data

[UCI Online Retail](https://archive.ics.uci.edu/dataset/352/online+retail): 541,909 invoice rows
from a UK gift shop, December 2010 to December 2011. The script downloads it on the first run.

Cleaning keeps 391,150 rows from 4,334 customers. It removes duplicates, cancelled invoices, rows
without a customer ID, free items, and entries that are not products (postage, bank fees).

## Method

1. Compute recency, number of orders and total revenue for each customer.
2. Take logs, because all three are heavily skewed, then standardize.
3. Compare k = 2..8 with the silhouette score and with stability: how well the clusters survive
   when KMeans is refitted on random 80% samples (adjusted Rand index, 1 = identical).
4. Fit KMeans and describe the clusters in original units.

![Choosing k](images/choosing_k.png)

**Why k = 4 and not 2?** The silhouette score is highest at k = 2 (0.43), but that only separates
active from inactive customers. k = 4 scores lower (0.34), is still stable (0.93), and gives groups
that call for different actions. This is a judgement call, not something the metric proves.

## Run

```bash
pip install -r requirements.txt
python customer_segmentation.py        # or --k 3
python -m pytest
```

## Limitations

- Customers do not form clearly separated groups. KMeans cuts a continuous cloud into useful
  parts, so customers near a border could belong to either side.
- Refunds are ignored, so revenue is before returns.
- The data covers one year. A customer who buys only every Christmas can look inactive.
