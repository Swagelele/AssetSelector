# Capital rotation

## Dashboard

```bash
pip install -e .
python -m streamlit run app/streamlit_app.py
```

The app downloads up to **5 years** of daily bars (see `DEFAULT_DOWNLOAD_PERIOD` in `config.py`) so absolute-performance horizons up to 5Y are covered.

## Headless snapshot (JSON)

For cron or a future Telegram bot:

```bash
python -m capital_rotation.run_snapshot --lookback 63
```

Use `--format table` for a fixed-width text table. Core logic lives in `capital_rotation` and does not import Streamlit.
