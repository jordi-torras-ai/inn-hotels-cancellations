# Predicting hotel cancellations with XGBoost

**AI as a Strategic Business Tool · Case 01 · Jordi Torras · EADA**

Seven reservations cross the alert threshold on 12 July. The front desk has time for three calls. Which guests should the manager contact, and how much room revenue could earlier notice save?

**[Open the interactive case](https://jordi-torras-ai.github.io/inn-hotels-cancellations/)** · [Run the notebook in Google Colab](https://colab.research.google.com/github/jordi-torras-ai/inn-hotels-cancellations/blob/main/Hotel%20cancellations.ipynb) · [Download the full project](https://github.com/jordi-torras-ai/inn-hotels-cancellations/archive/refs/heads/main.zip)

[![The INN Hotels Group case opens with a seaside hotel and a choice to start the case or try the model.](https://raw.githubusercontent.com/jordi-torras-ai/inn-hotels-cancellations/main/site/preview.png)](https://jordi-torras-ai.github.io/inn-hotels-cancellations/)

## Try it in your browser

The [interactive case](https://jordi-torras-ai.github.io/inn-hotels-cancellations/) runs without an account or Python installation. For offline use, download the full project above, extract the ZIP and open `index.html`. The page contains the model, data, charts and a smaller Python download.

1. **Explore the data.** In [Data](https://jordi-torras-ai.github.io/inn-hotels-cancellations/#data), compare cancellations by lead time, sales channel and special requests. Check how many bookings each rate represents.
2. **Choose a threshold.** In [Results](https://jordi-torras-ai.github.io/inn-hotels-cancellations/#test), try 60%, 20% and 80%. Select each cell of the confusion matrix to see what the decision costs the hotel or the guest.
3. **Run the front desk.** In [Decisions](https://jordi-torras-ai.github.io/inn-hotels-cancellations/#desk), start with 12 July 2018, a 60% threshold and no daily limit. Pick three guests. Set the daily call limit to three, then select **Reveal outcomes**. Did your choices match the model’s? **Export alerts** saves the filtered list without outcomes.
4. **Try a new booking.** Select a booking ID. Change the price or lead time and watch the score update. Your changes leave the historical review list intact.
5. **Make a recommendation.** In [Impact](https://jordi-torras-ai.github.io/inn-hotels-cancellations/#impact), adjust the share of extra nights resold, discount and cost per call. Choose a policy and explain what you would measure in a pilot.

The threshold and call limit apply across all 92 test days. The date filter changes only the manager’s list and CSV export. Alerts help staff offer assistance. A reservation stays active until a guest confirms a cancellation. This exercise sends no messages.

## Run the notebook

[Open in Colab](https://colab.research.google.com/github/jordi-torras-ai/inn-hotels-cancellations/blob/main/Hotel%20cancellations.ipynb) and select **Runtime → Run all**, or open [Hotel cancellations.ipynb](https://github.com/jordi-torras-ai/inn-hotels-cancellations/blob/main/Hotel%20cancellations.ipynb) in Jupyter. The notebook reads `INNHotelsGroup.csv` from its working directory or downloads the original Kaggle archive. If Kaggle is unavailable, upload the included CSV to the runtime and rerun the cells.

Change `threshold` and `daily_limit` to test your own review policy. The notebook saves a model and a manager’s list in the runtime. In Colab, download these files before the session ends if you want to keep them.

## Run Python locally

Use Python 3.12. If you already extracted the ZIP, open a terminal in its folder and skip the first two commands.

```sh
git clone https://github.com/jordi-torras-ai/inn-hotels-cancellations.git
cd inn-hotels-cancellations
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python hotel.py score example_bookings.csv results/my_predictions.csv
```

On Windows, use `py -3.12 -m venv .venv` and activate with `.venv\Scripts\Activate.ps1` in PowerShell.

The saved model scores 20 example bookings and flags five at the default threshold. Open `results/my_predictions.csv` and look for `review=True`. To try a wider threshold with a limit of three reviews per booking date, run

```sh
python hotel.py score example_bookings.csv results/wider_review.csv --threshold 0.20 --daily-limit 3
```

For your own data, copy the column names from `example_bookings.csv`. Supply a unique booking ID, valid arrival date, lead time in days, nightly room price in euros, at least one guest and at least one night. Parking and repeat-guest flags take 0 or 1. See `model/schema.json` for category labels. Omit the outcome column. Include all bookings for each day in a single batch if you use a daily limit. Ties are resolved by booking ID.

### Retrain and verify

```sh
python hotel.py train
python -m unittest -v test_hotel.py
```

Training checks the original CSV’s SHA-256 checksum and replaces the fitted model, example inputs and backtest files. The reference run used Python 3.12.11 and XGBoost 2.1.0. Other versions or hardware may produce small numerical differences.

| File | Purpose |
| --- | --- |
| `model/cancellations.json` and `model/schema.json` | Saved XGBoost model, feature order and categories |
| `results/manager_alerts.csv` | Historical review list with outcomes removed |
| `results/test_predictions.csv` | All test scores and observed outcomes for evaluation |
| `results/report.json` | Data checks, group totals, metrics, baselines and revenue exposure |

## What the model found

The [Kaggle dataset](https://www.kaggle.com/datasets/mariyamalshatta/inn-hotels-group) contains 36,275 reservations. We excluded 37 invalid calendar dates and 78 zero-night stays from modelling. We trained on arrivals through May 2018, used June arrivals for early stopping and tested on 5,432 bookings made from July through September. We estimated booking dates by subtracting lead time from arrival dates.

| Review policy | Bookings reviewed | Cancellations identified |
| --- | ---: | ---: |
| Booked at least 90 days ahead | 653 | 260 |
| Highest XGBoost scores across the test period | 653 | 357 |
| Score of at least 60% | 144 | 91 |
| Score of at least 60%, up to three calls per day | 117 | 77 |

The equal-workload comparison is retrospective. The daily limit simulates a decision the front desk could make each morning. The test ROC AUC was 0.801. At 60% with no daily cap, precision was 63.2% and recall was 6.8%. Mean risk was 14.5% while 24.5% of guests cancelled. Use scores for ranking and check calibration on fresh bookings before a rollout.

The source ends in December 2018, limiting coverage of long-lead bookings. Verify that each input, especially special requests and price, was available when the guest booked.

The 91 flagged cancellations represent 344 room nights and €67,515.54 in quoted room value, assuming one room per booking. The file has no records of outreach or resale. If outreach helps resell 15% of those nights at a 20% discount and reviews cost €2 each, the estimated additional sales less review costs are €7,813.86. The calculation excludes commissions, cancellation fees and other costs.

## Sources and page maintenance

INN Hotels Group is a fictional teaching case inspired by a real business problem. Jordi Torras’s original Spanish case supplies the workflow and illustrative dollar figures. The separate euro scenario uses the [INN Hotels Group dataset by Mariyam Al Shatta](https://www.kaggle.com/datasets/mariyamalshatta/inn-hotels-group), version 1, CC0.

To edit the page, use the full repository. Change the files in `site/` and rebuild the standalone HTML with

```sh
python -m pip install pygments==2.18.0
python build.py
```

Commit the rebuilt `index.html` with the source changes. The smaller Python ZIP inside the page excludes the page sources. If changing the model or data, refresh the notebook outputs and verify the examples and browser predictions. The page embeds the Inter typeface and its licence, the course logo and a generated hotel illustration.
