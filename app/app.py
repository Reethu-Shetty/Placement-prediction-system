from flask import Flask, render_template, request
import joblib
import numpy as np
import os

app = Flask(__name__)
BASE = os.path.dirname(os.path.abspath(__file__))
MODELDIR = os.path.join(BASE, '..', 'model', 'models')

# Load artifacts
scaler = joblib.load(os.path.join(MODELDIR, 'scaler.pkl'))
lr = joblib.load(os.path.join(MODELDIR, 'lr_model.pkl'))
rf = joblib.load(os.path.join(MODELDIR, 'rf_model.pkl'))

FEATURES = [
    'cgpa', 'tenth_percent', 'twelfth_percent',
    'num_projects', 'internships', 'coding_score',
    'extra_curricular', 'algorithms_course', 'university_rank'
]

@app.route('/', methods=['GET', 'POST'])
def index():
    result = None
    if request.method == 'POST':
        try:
            values = [float(request.form.get(f)) for f in FEATURES]
        except Exception:
            result = {'error': 'Invalid input. Please enter valid numbers.'}
            return render_template('index.html', result=result)

        X = np.array(values).reshape(1, -1)
        X_scaled = scaler.transform(X)

        lr_prob = float(lr.predict_proba(X_scaled)[:, 1])
        rf_prob = float(rf.predict_proba(X)[:, 1])
        avg_prob = (lr_prob + rf_prob) / 2.0

        # Handle NA case for rank
        rank_note = " (No rank data provided)" if values[-1] == 0 else ""

        if avg_prob > 0.75:
            recommendation = f'High chance of placement{rank_note} — focus on interview preparation.'
        elif avg_prob > 0.45:
            recommendation = f'Moderate chance{rank_note} — improve coding skills and add more projects.'
        else:
            recommendation = f'Low chance{rank_note} — strengthen fundamentals and gain internships.'

        result = {
            'lr_prob': round(lr_prob, 3),
            'rf_prob': round(rf_prob, 3),
            'avg_prob': round(avg_prob, 3),
            'recommendation': recommendation
        }

    return render_template('index.html', result=result)

if __name__ == '__main__':
    app.run(debug=True)
