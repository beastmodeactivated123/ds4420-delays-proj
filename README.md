# Predicting U.S. Flight Delays

DS 4420 Final Project - Ray Gutierrez and Ivina Wang

We use BTS on-time data from 2025-2026 (about 12 million flights) to study which flights arrive 15+ minutes late.

- mlp.py: neural network that predicts whether a flight will be late from schedule info only (carrier, airports, month, day, hour, distance). Trained on 2025, tested on 2026.
- bayesian.ipynb: Bayesian model of delay rates by carrier and origin airport.

## How to run

    pip install -r requirements.txt
    python download.py   # downloads raw data to data/raw/
    python clean.py      # creates data/processed/flights.parquet
    python mlp.py        # MLP results and figures

Then run bayesian.ipynb in Jupyter. The data folder is not in the repo, so download.py and clean.py must be run first.

Results are saved in results/ and figures in figures/.

## Data

Source: Bureau of Transportation Statistics, https://www.transtats.bts.gov

Cancelled and diverted flights are removed. A flight counts as late if it arrives 15 or more minutes after its scheduled time.
