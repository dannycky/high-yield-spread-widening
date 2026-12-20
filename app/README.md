# Watchlist replay app

A small Streamlit app that replays the 46 test months (2022-01 to 2025-10) for three methods: the spread rule, XGBoost on market inputs, and XGBoost with fundamentals.

- **One month:** the review list, the model's main reasons for each bond, what happened the month after, the share of all bonds that widened, the price loss each list caught, and the bonds two lists share. It opens on March 2025, the month-end before the April tariff shock.
- **All months:** totals, hits month by month, and each model's average lead over the spread rule with its 95% interval, and an exploratory look at bonds on two lists.
- **Bond history:** the months when one bond was listed, by which method, and its outcomes.

Research demo, not investment advice.

## Run it locally

The app reads one small file, `app/data/watchlist.parquet`, which is not in the repository because it is bond-level. Run `./run.sh` in the project folder first, then:

```bash
.venv/bin/python app/prepare_data.py
```

```bash
python3.12 -m venv app/.venv && app/.venv/bin/pip install -r app/requirements.txt
```

```bash
app/.venv/bin/streamlit run app/app.py
```

## Data modes

| Mode | File | Contents |
|---|---|---|
| default (`--public`) | `app/data/watchlist.parquet` | Derived fields only: month, neutral bond ID, rating bucket, method, rank, list flags, widened yes/no, reason texts, rounded price loss, and monthly totals over all bonds |
| `--full` | `app/data/watchlist_full.parquet` | Adds the CUSIP and raw source fields (price, yield, spread, fundamentals). **Local use only** |

**Bond IDs** such as "Bond 0014" stand in for CUSIPs. They are assigned at random and stay the same across months. The script saves the key in `app/data/bond_ids.parquet`, so that rebuilds keep the same IDs. Keep the key private, and delete it only to draw new IDs.

To view the full file, set `WATCHLIST_DATA=app/data/watchlist_full.parquet` before starting the app.

**Price loss** is estimated by discounting each bond's cash flows again after the spread change ("full repricing" in section 7 of [RESULTS.md](../RESULTS.md)). It excludes Treasury moves and coupon income. The main table there uses a duration formula instead, so its totals differ slightly from the app's.

## Test it

The tests use made-up data, so they run without the real file. GitHub Actions is set up to run them too.

```bash
app/.venv/bin/pip install -r app/requirements-dev.txt
```

```bash
app/.venv/bin/python -m pytest tests/test_app.py
```

Deployment steps are in [DEPLOY.md](DEPLOY.md).
