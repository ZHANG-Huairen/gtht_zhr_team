# Environment

## Directory Structure

- `main.py`: submission entrypoint
- `utils.py`: feature engineering and model inference utilities
- `data/`: input csv files
- `output/`: prediction results
- `Report_xsy.md` / `Report_xsy.pdf`: project report

## Tested Runtime

- Python `3.11.15`
- `numpy == 2.4.1`
- `pandas == 3.0.0`
- `lightgbm == 4.6.0`

## Run

```bash
python main.py
```

Optional arguments:

```bash
python main.py --data-dir ./data --output-dir ./output
```
