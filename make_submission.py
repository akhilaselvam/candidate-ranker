import pandas as pd

df = pd.read_csv('output/ranked_candidates.csv')

submission = pd.DataFrame()
submission['candidate_id'] = df['candidate_id']
submission['rank'] = df['rank']
submission['score'] = (df['composite_score'] / 100).round(3)

def make_reasoning(row):
    title = str(row.get('current_title', 'Professional'))
    exp = row.get('years_experience', 0)
    skills = int(row.get('skills_score', 0) / 10)
    sem = row.get('semantic_score', 0)
    exp_score = row.get('experience_score', 0)
    return (
        f"{title} with {exp} yrs; "
        f"{skills} AI core skills; "
        f"semantic match {sem:.1f}/100; "
        f"exp score {exp_score:.1f}/100"
    )

submission['reasoning'] = df.apply(make_reasoning, axis=1)
submission = submission.sort_values('rank').reset_index(drop=True)
submission.to_csv('output/submission.csv', index=False)

print('SUCCESS! Submission file created.')
print(f'Total candidates: {len(submission)}')
print()
print(submission.head(10).to_string())