"""
Generate a synthetic dataset for placement prediction and save to CSV.
Run: python data/generate_dataset.py
"""
import numpy as np
import pandas as pd
import os

os.makedirs('data', exist_ok=True)

np.random.seed(42)
N = 2000

# Features
cgpa = np.round(np.random.normal(7.0, 0.8, N), 2)
tenth = np.round(np.random.normal(75, 10, N), 1)
twelfth = np.round(np.random.normal(75, 10, N), 1)
num_projects = np.random.poisson(1.5, N)
internships = np.random.poisson(0.6, N)
coding_score = np.clip(np.random.normal(60, 18, N), 0, 100)
extra_curricular = np.random.binomial(1, 0.3, N)
algorithms_course = np.random.binomial(1, 0.55, N)

# Include 0 as NA (no rank)
university_rank = np.random.choice(
    [0, 1, 2, 3, 4, 5],
    size=N,
    p=[0.2, 0.15, 0.25, 0.25, 0.1, 0.05]
)

# Base placement log-odds model
logit = (
    1.2 * (cgpa - 6) +
    0.02 * (coding_score - 50) +
    0.4 * internships +
    0.25 * num_projects +
    0.3 * algorithms_course +
    0.15 * extra_curricular -
    0.15 * np.where(university_rank == 0, 0, university_rank - 1)
)

prob = 1 / (1 + np.exp(-logit))
placed = np.random.binomial(1, prob)

df = pd.DataFrame({
    'cgpa': cgpa,
    'tenth_percent': tenth,
    'twelfth_percent': twelfth,
    'num_projects': num_projects,
    'internships': internships,
    'coding_score': coding_score,
    'extra_curricular': extra_curricular,
    'algorithms_course': algorithms_course,
    'university_rank': university_rank,
    'placed': placed
})

df['cgpa'] = df['cgpa'].clip(0, 10)
df.to_csv('data/sample_students.csv', index=False)
print('Saved data/sample_students.csv with', len(df), 'rows')
