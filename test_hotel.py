"""Run with python -m unittest -v test_hotel.py after training."""
import tempfile
import unittest
from hotel import ROOT, MODEL, RESULTS, load_case, split, features, score, measures, list_bookings
import pandas as pd
import numpy as np
import xgboost as xgb
import json

class HotelTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.df=load_case()
        cls.train,cls.val,cls.test=split(cls.df)
        cls.report=json.loads((RESULTS/'report.json').read_text())
        cls.schema=json.loads((MODEL/'schema.json').read_text())
        cls.results=pd.read_csv(RESULTS/'test_predictions.csv').set_index('Booking_ID')

    def test_population(self):
        self.assertEqual(len(self.df),36275)
        self.assertEqual(self.df.cancelled.sum(),11885)
        self.assertEqual([len(s) for s in [self.train,self.val,self.test]],[16840,3197,5432])
        self.assertTrue(self.train.arrival.max()<self.val.arrival.min())
        self.assertTrue(self.val.arrival.max()<self.test.booked.min())
        self.assertEqual(set(self.results.index),set(self.test.Booking_ID))
        self.assertFalse(set(self.schema['columns'])&{'Booking_ID','cancelled','booking_status','arrival_year'})
        for items in self.report['eda'].values():
            self.assertEqual(sum(r[1] for r in items),len(self.df))
            self.assertEqual(sum(r[2] for r in items),self.df.cancelled.sum())

    def test_predictions(self):
        model=xgb.Booster()
        model.load_model(MODEL/'cancellations.json')
        X=features(self.test.drop(columns=['booking_status','cancelled']),self.schema['columns'])
        p=model.predict(xgb.DMatrix(X)).astype(float)
        np.testing.assert_allclose(p,self.results.loc[self.test.Booking_ID,'score'],atol=1e-7)
        stats=measures(self.test.cancelled,p,self.schema['cutoff'])
        self.assertEqual(stats,self.report['test_metrics'])
        self.assertGreater(stats['auc'],0.75)
        flags=pd.read_csv(RESULTS/'manager_alerts.csv')
        self.assertEqual(set(flags.Booking_ID),set(self.test.loc[p>=self.schema['cutoff'],'Booking_ID']))
        self.assertNotIn('actual_cancelled',flags)
        self.assertEqual(len(flags),stats['tp']+stats['fp'])
        self.assertTrue(flags.score.is_monotonic_decreasing)
        tp=self.results[self.results.review & self.results.actual_cancelled.eq(1)]
        self.assertAlmostEqual(tp.value_eur.sum(),self.report['flagged_cancelled_value_eur'],places=2)
        self.assertEqual(tp.nights.sum(),self.report['flagged_cancelled_nights'])

    def test_daily_budget(self):
        risk = self.results.loc[self.test.Booking_ID,'score'].to_numpy()
        batch = list_bookings(self.test, risk, 0.60, 3)
        limited = batch[batch.review]
        self.assertEqual(len(limited), 117)
        self.assertEqual(self.test.cancelled.loc[limited.index].sum(), 77)
        self.assertTrue(limited.groupby('booked').size().le(3).all())
        self.assertTrue(limited.score.ge(0.60).all())
        self.assertEqual(limited[limited.booked=='2018-07-12'].Booking_ID.tolist(),
                         ['INN16265','INN20951','INN13517'])
        with self.assertRaises(ValueError):
            list_bookings(self.test, risk, 0.60, 0)

    def test_new_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            out=tmp+'/predictions.csv'
            score(ROOT/'example_bookings.csv',out)
            batch=pd.read_csv(out)
            np.testing.assert_allclose(batch.score,self.results.loc[batch.Booking_ID,'score'],atol=1e-7)
            self.assertTrue(batch.review.any() and (~batch.review).any())
            bad=pd.read_csv(ROOT/'example_bookings.csv')
            bad.loc[0,'arrival_month']=13
            bad.to_csv(tmp+'/bad.csv',index=False)
            with self.assertRaises(ValueError):
                score(tmp+'/bad.csv',out)

if __name__=='__main__':
    unittest.main()
