"""INN Hotels Group • train the model, reproduce the backtest, score a new CSV."""
from pathlib import Path
import argparse
import hashlib
import json

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import (accuracy_score, average_precision_score, brier_score_loss,
                             confusion_matrix, precision_score, recall_score, roc_auc_score)

ROOT = Path(__file__).resolve().parent
RAW = ROOT / 'INNHotelsGroup.csv'
MODEL = ROOT / 'model'
RESULTS = ROOT / 'results'
SHA256 = 'd25e1d4680b2b91bcf5fd0a6b690f26c3bdfd52eb4e434e69018cb7bd60f6782'
CUTOFF = 0.60  # Illustrative review policy, fixed before testing.
CATEGORIES = ['type_of_meal_plan', 'room_type_reserved', 'market_segment_type']
NUMERIC = ['no_of_adults', 'no_of_children', 'no_of_weekend_nights',
           'no_of_week_nights', 'required_car_parking_space', 'lead_time',
           'arrival_month', 'arrival_date', 'repeated_guest',
           'no_of_previous_cancellations', 'no_of_previous_bookings_not_canceled',
           'avg_price_per_room', 'no_of_special_requests']
INPUTS = ['Booking_ID', 'arrival_year'] + NUMERIC + CATEGORIES


def prepare(df):
    """Use only the calendar, quoted price, guest history and booking details."""
    df = df.copy()
    missing = set(INPUTS) - set(df)
    if missing:
        raise ValueError(f'Missing columns: {sorted(missing)}')
    if df.Booking_ID.duplicated().any() or df[INPUTS].isna().any().any():
        raise ValueError('Provide a unique booking ID and all booking-time values.')
    for col in ['arrival_year'] + NUMERIC:
        s = pd.to_numeric(df[col], errors='raise')
        if not np.isfinite(s).all() or (s < 0).any() or (col != 'avg_price_per_room' and (s % 1 != 0).any()):
            raise ValueError(f'Check values in {col}')
        df[col] = s
    if not df[['repeated_guest', 'required_car_parking_space']].isin([0, 1]).all().all():
        raise ValueError('Parking and returning guest must be binary flags.')
    if ((df.no_of_adults + df.no_of_children) == 0).any():
        raise ValueError('A reservation must have at least one guest.')
    df['arrival'] = pd.to_datetime(dict(year=df.arrival_year, month=df.arrival_month,
                                        day=df.arrival_date), errors='coerce')
    df['booked'] = df.arrival - pd.to_timedelta(df.lead_time, unit='D')
    df['nights'] = df.no_of_week_nights + df.no_of_weekend_nights
    df['value_eur'] = (df.nights * df.avg_price_per_room).round(2)
    return df


def features(df, columns=None):
    """One-hot encode text fields. Inference uses the original training schema."""
    x = df[NUMERIC + CATEGORIES].copy()
    x['arrival_weekday'] = df.arrival.dt.dayofweek
    x['booking_weekday'] = df.booked.dt.dayofweek
    x['nights'] = df.nights
    x['guests'] = df.no_of_adults + df.no_of_children
    x['value_eur'] = df.value_eur
    x = pd.get_dummies(x, columns=CATEGORIES, dtype=int)
    if columns is not None:
        x = x.reindex(columns=columns, fill_value=0)
    return x


def fit_model(x_train, y_train, x_val, y_val):
    train_data = xgb.DMatrix(x_train, label=y_train)
    val_data = xgb.DMatrix(x_val, label=y_val)
    params = dict(objective='binary:logistic', eval_metric='logloss',
                  eta=0.055, max_depth=5, min_child_weight=5, subsample=0.90,
                  colsample_bytree=0.85, reg_lambda=2, tree_method='hist',
                  seed=42, nthread=4)
    model = xgb.train(params, train_data, num_boost_round=450,
                      evals=[(val_data, 'validation')], early_stopping_rounds=35,
                      verbose_eval=False)
    return model[:model.best_iteration + 1]


def measures(y, risk, threshold=CUTOFF):
    flagged = risk >= threshold
    tn, fp, fn, tp = confusion_matrix(y, flagged, labels=[0, 1]).ravel()
    return dict(tn=int(tn), fp=int(fp), fn=int(fn), tp=int(tp),
                accuracy=accuracy_score(y, flagged), precision=precision_score(y, flagged, zero_division=0),
                recall=recall_score(y, flagged, zero_division=0),
                auc=roc_auc_score(y, risk), average_precision=average_precision_score(y, risk),
                brier=brier_score_loss(y, risk))


def load_case():
    if hashlib.sha256(RAW.read_bytes()).hexdigest() != SHA256:
        raise ValueError('The CSV differs from the original Kaggle download. Check the source.')
    df = prepare(pd.read_csv(RAW))
    df['cancelled'] = df.booking_status.map({'Canceled': 1, 'Not_Canceled': 0})
    assert df.cancelled.notna().all()
    return df


def split(df):
    valid = df.arrival.notna() & (df.nights > 0)
    train = df.loc[valid & (df.arrival < '2018-06-01')]
    val = df.loc[valid & df.arrival.between('2018-06-01', '2018-06-30')]
    test = df.loc[valid & df.booked.between('2018-07-01', '2018-09-30')]
    assert train.arrival.max() < val.arrival.min()
    assert val.arrival.max() < test.booked.min()
    return train, val, test


def matching_rates(df, column, order=None):
    tab = df.groupby(column, observed=True).cancelled.agg(['size', 'sum'])
    if order is not None:
        tab = tab.reindex(order)
    return [[str(k), int(row['size']), int(row['sum'])] for k, row in tab.iterrows()]


def explore(df):
    lead_labels = ['0–7 days', '8–30', '31–60', '61–90', '91–120', '121–180', '181+']
    groups = df.assign(
        advance=pd.cut(df.lead_time, [-1, 7, 30, 60, 90, 120, 180, np.inf], labels=lead_labels),
        requests=df.no_of_special_requests.clip(upper=3).map({0:'None',1:'One',2:'Two',3:'Three or more'}),
        price=pd.cut(df.avg_price_per_room, [-1, 0, 75, 100, 125, 150, np.inf],
                     labels=['€0', '€0.01–75', '€75.01–100', '€100.01–125', '€125.01–150', 'Over €150']),
        month=df.arrival_month.map(dict(enumerate('Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec'.split(),1))))
    return dict(lead=matching_rates(groups, 'advance'),
                channel=matching_rates(groups, 'market_segment_type', ['Online','Offline','Corporate','Aviation','Complementary']),
                requests=matching_rates(groups, 'requests', ['None','One','Two','Three or more']),
                price=matching_rates(groups,'price'),
                month=matching_rates(groups, 'month', 'Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec'.split()))


def list_bookings(df, risk, threshold, daily_limit=None):
    view = df[['Booking_ID', 'booked', 'arrival', 'market_segment_type', 'lead_time',
               'nights', 'avg_price_per_room', 'value_eur']].copy()
    view['score'] = risk.astype(float)
    view = view.sort_values(['score', 'Booking_ID'], ascending=[False, True])
    view['review'] = view.score >= threshold
    if daily_limit is not None:
        if not isinstance(daily_limit, int) or daily_limit < 1:
            raise ValueError('Daily limit must be a positive integer.')
        # Scores descend within each day. Ties use the booking ID.
        view['review'] &= view.groupby('booked').cumcount() < daily_limit
    return view


def train_case():
    MODEL.mkdir(exist_ok=True)
    RESULTS.mkdir(exist_ok=True)
    df = load_case()
    train, val, test = split(df)
    x_train = features(train)
    x_val = features(val, x_train.columns)
    x_test = features(test, x_train.columns)
    model = fit_model(x_train, train.cancelled, x_val, val.cancelled)
    trees = model.num_boosted_rounds()
    model.save_model(MODEL / 'cancellations.json')
    schema = dict(inputs=INPUTS, columns=x_train.columns.tolist(), cutoff=CUTOFF,
                  categories={c: sorted(train[c].unique().tolist()) for c in CATEGORIES})
    (MODEL / 'schema.json').write_text(json.dumps(schema, indent=2)+'\n')

    risk = model.predict(xgb.DMatrix(x_test)).astype(float)
    y = test.cancelled
    queue = list_bookings(test, risk, CUTOFF)
    queue[queue.review].to_csv(RESULTS / 'manager_alerts.csv', index=False)
    queue['actual_cancelled'] = y
    queue.to_csv(RESULTS / 'test_predictions.csv', index=False)
    # A mix of alerts and routine bookings for the walkthrough, with labels removed.
    demo = pd.concat([test.loc[risk >= CUTOFF].sample(5, random_state=42),
                      test.loc[risk < CUTOFF].sample(15, random_state=42)])
    demo[INPUTS].sample(frac=1, random_state=42).to_csv(ROOT / 'example_bookings.csv', index=False)
    hit = test.loc[(risk >= CUTOFF) & y.eq(1)]
    # Use the same number of reviews for a retrospective ranking comparison.
    k = int((test.lead_time >= 90).sum())
    report = dict(test_cancellations=int(y.sum()), test_mean_score=float(risk.mean()),
                  top_k=k, top_k_hits=int(queue.iloc[:k].actual_cancelled.sum()),
                  sha256=SHA256, input_rows=len(df), cancelled=int(df.cancelled.sum()),
                  invalid_dates=int(df.arrival.isna().sum()), zero_nights=int(df.nights.eq(0).sum()),
                  zero_price=int(df.avg_price_per_room.eq(0).sum()),
                  training=len(train), validation=len(val), test=len(test), trees=trees,
                  feature_count=len(x_train.columns), threshold=CUTOFF,
                  validation_metrics=measures(val.cancelled,model.predict(xgb.DMatrix(x_val))),
                  test_metrics=measures(y,risk), baseline_keep=measures(y,np.zeros(len(y))),
                  baseline_90_days=measures(y,(test.lead_time>=90).astype(int)),
                  flagged_cancelled_nights=int(hit.nights.sum()),
                  flagged_cancelled_value_eur=round(float(hit.value_eur.sum()),2),
                  eda=explore(df))
    (RESULTS / 'report.json').write_text(json.dumps(report,indent=2,ensure_ascii=False)+'\n')
    print(json.dumps({k:v for k,v in report.items() if k!='eda'},indent=2))


def score(input_file, output_file, threshold=None, daily_limit=None):
    """Score new reservations from a CSV without training or reading test labels."""
    schema = json.loads((MODEL/'schema.json').read_text())
    model = xgb.Booster()
    model.load_model(MODEL/'cancellations.json')
    df = prepare(pd.read_csv(input_file))
    if df.arrival.isna().any() or df.nights.eq(0).any():
        raise ValueError('Check arrival dates and stay lengths before scoring.')
    for col, allowed in schema['categories'].items():
        if not df[col].isin(allowed).all():
            raise ValueError(f'Unknown {col}. Expected one of {allowed}')
    cutoff = schema['cutoff'] if threshold is None else threshold
    if not 0 <= cutoff <= 1:
        raise ValueError('Threshold must be between 0 and 1.')
    risk = model.predict(xgb.DMatrix(features(df, schema['columns'])))
    result = list_bookings(df, risk, cutoff, daily_limit)
    result.to_csv(output_file, index=False)
    print(f'{len(result)} scored, {result.review.sum()} to review at {cutoff:.0%}. Saved {output_file}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command',required=True)
    sub.add_parser('train')
    scoring = sub.add_parser('score')
    scoring.add_argument('input',type=Path)
    scoring.add_argument('output',type=Path)
    scoring.add_argument('--threshold',type=float)
    scoring.add_argument('--daily-limit', type=int, help='Maximum reviews per booking date in this batch')
    args = parser.parse_args()
    if args.command=='train':
        train_case()
    else:
        score(args.input,args.output,args.threshold,args.daily_limit)
