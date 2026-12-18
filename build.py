"""Bundle the classroom story, data and XGBoost scorer into one offline HTML file."""
import base64
import csv
import inspect
import io
import json
from pathlib import Path
import zipfile

from pygments import highlight
from pygments.formatters import HtmlFormatter
from pygments.lexers import PythonLexer
from hotel import ROOT, MODEL, RESULTS, features, fit_model, split, load_case

SITE = ROOT / 'site'
def encode(data):
    return base64.b64encode(data).decode('ascii')

def packed(obj):
    return json.dumps(obj, separators=(',', ':'), ensure_ascii=False, allow_nan=False).replace('</','<\\/')

def payload():
    model = json.loads((MODEL / 'cancellations.json').read_text())['learner']
    assert model['objective']['name'] == 'binary:logistic'
    schema = json.loads((MODEL/'schema.json').read_text())
    assert schema['columns'] == model['feature_names']
    trees = []
    for tree in model['gradient_booster']['model']['trees']:
        # No missing inputs or categorical tree nodes. Each node is a leaf weight
        # or [feature index, strict split value, left child, right child].
        assert not any(tree['split_type'])
        trees.append([v if l == -1 else [f, v, l, r] for f,v,l,r in
                      zip(tree['split_indices'],tree['split_conditions'],
                          tree['left_children'],tree['right_children'])])
    _, _, test = split(load_case())
    import pandas as pd
    results = pd.read_csv(RESULTS/'test_predictions.csv')
    assert set(test.Booking_ID)==set(results.Booking_ID)
    # Store only non-derived predictors. Code in site/story.js recomputes
    # calendar fields, stay value, guest and night totals for every interaction.
    keys = schema['inputs']
    inputs = test.set_index('Booking_ID').loc[results.Booking_ID, keys[1:]]
    rows = [[r.Booking_ID,r.score,int(r.actual_cancelled),*row]
            for r,row in zip(results.itertuples(),inputs.values.tolist())]
    stats = json.loads((RESULTS/'report.json').read_text())
    assert len(rows)==stats['test'] and len(trees)==stats['trees']
    assert all(abs(a-b)<1e-8 for a,b in zip(results.score,results.score.sort_values(ascending=False)))
    return dict(stats=stats, keys=keys[1:], fields=schema['columns'],
                categories=schema['categories'], rows=rows, trees=trees,
                base=float(model['learner_model_param']['base_score']))

def snippets():
    snippets=[
        ("Time split", inspect.getsource(split).strip()),
        ("Features",inspect.getsource(features).strip()),
        ("Train",inspect.getsource(fit_model).strip()),
        ("Predict", """risk = model.predict(xgb.DMatrix(x_test))
flagged = risk >= 0.60
tn, fp, fn, tp = confusion_matrix(
    test.cancelled, flagged, labels=[0, 1]
).ravel()

# Only the manager's review list goes to the front desk.
queue = list_bookings(test, risk, 0.60)
alerts = queue[queue.review]""")]
    return ''.join(f'<div class="snippet" id="code{i}" data-label="{label}"><pre tabindex="0"><code>'+
                   highlight(src, PythonLexer(), HtmlFormatter(nowrap=True))+
                   '</code></pre></div>' for i,(label,src) in enumerate(snippets))

def download():
    b=io.BytesIO()
    with zipfile.ZipFile(b,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=9) as z:
        files=['hotel.py','INNHotelsGroup.csv','example_bookings.csv','requirements.txt',
               'model/cancellations.json','model/schema.json','results/report.json','README.md',
               'Hotel cancellations.ipynb','test_hotel.py',
               'results/test_predictions.csv','results/manager_alerts.csv']
        for f in files:
            z.write(ROOT/f,f)
    return encode(b.getvalue())

def build():
    html=(SITE/'template.html').read_text()
    for key,val in {
        'STYLE':(SITE/'style.css').read_text(),'BOOT':(SITE/'story.js').read_text(),
        'CODE':snippets(),'DATA':packed(payload()),'ZIP':download(),
        'LICENSE':(SITE/'Inter-LICENSE.txt').read_text(),
        'FONT':encode((SITE/'inter.woff2').read_bytes()),
        'IMAGE':encode((SITE/'hotel.png').read_bytes()),
        'LOGO':encode((SITE/'eada.png').read_bytes())
    }.items():
        assert '{{'+key+'}}' in html,key
        html=html.replace('{{'+key+'}}',val)
    output=ROOT/'index.html'
    output.write_text(html)
    print(f'{output} • {output.stat().st_size/1e6:.1f} MB')
if __name__=='__main__':
    build()
