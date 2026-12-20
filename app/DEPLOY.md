# Deploying to Streamlit Community Cloud

**Before anything else:** check that the terms of the bond data allow the derived file to be shown publicly. `app/data/watchlist.parquet` holds no CUSIPs, raw prices, yields, spreads, returns or fundamentals, but it does hold rating buckets and values derived from the source data. Neutral IDs are not full anonymity: someone who already has the source data could match bonds by their outcomes. Never deploy or commit `watchlist_full.parquet` or `bond_ids.parquet`, which hold CUSIPs.

## 1. Build the public file

```bash
.venv/bin/python app/prepare_data.py
```

## 2. Decide how the app gets the file

`app/data/` is gitignored, so the file does not reach the cloud by itself. Pick one:

- **A link kept in secrets.** Upload the file to storage that gives a direct HTTPS download link, such as a signed link to a private bucket. The app downloads it when there is no local file. The link stays out of the repository, but the app still shows the data to every visitor, and a signed link stops working when it expires.
- **Commit the file**, only if the data terms allow redistribution:
  ```bash
  git add -f app/data/watchlist.parquet
  ```

## 3. Create the app

1. Push the branch to GitHub and sign in at <https://share.streamlit.io> with the GitHub account that owns the repository.
2. Choose **Create app**, then the repository and branch. Set the main file path to `app/app.py`.
3. In the advanced settings choose Python 3.12. If you chose the link, add it under secrets:
   ```toml
   watchlist_url = "https://…/watchlist.parquet"
   ```
4. Deploy. Streamlit looks for `requirements.txt` next to `app.py` first, so it installs `app/requirements.txt` and not the larger file used for the study.

## 4. Check it

- The page opens on March 2025 at 10% with XGBoost + fundamentals: 33 bonds, 22 of them widened, against 17 for the spread rule.
- The **All months** tab shows 464, 518 and 525 widened bonds at 10%.
- The table shows IDs such as "Bond 0014", not CUSIPs.
- No raw price, yield or spread column appears in the table.

To update the data, rebuild the file, replace it in storage (or commit it again), and reboot the app, because it caches the data.
