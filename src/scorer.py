import numpy as np
import re

WEIGHTS = {
    'semantic_similarity': 0.40,
    'skills_match':        0.25,
    'experience_match':    0.20,
    'education_bonus':     0.08,
    'activity_bonus':      0.07,
}


def score_skills_match(flat: dict, required_skills: list) -> float:
    if not required_skills:
        return 50.0
    text = ' '.join([
        str(flat.get('skills_text', '')),
        str(flat.get('summary', '')),
        str(flat.get('headline', '')),
        str(flat.get('career_history_text', '')),
        str(flat.get('current_industry', '')),
        str(flat.get('certifications', '')),
    ]).lower()
    matched = sum(1 for skill in required_skills if skill.lower() in text)
    return (matched / len(required_skills)) * 100


def score_experience_match(flat: dict, required_years) -> float:
    if required_years is None:
        return 50.0
    try:
        candidate_years = float(str(
            flat.get('years_of_experience', 0) or 0
        ).replace('+', '').strip())
    except (ValueError, TypeError):
        return 40.0

    required = float(required_years)
    if candidate_years == 0:
        return 35.0
    if candidate_years >= required:
        bonus = min((candidate_years - required) / 10, 1.0) * 20
        return min(100.0, 80.0 + bonus)
    else:
        ratio = candidate_years / required
        return max(0.0, ratio * 70)


def score_education(flat: dict) -> float:
    edu_text = str(flat.get('education', '')).lower()
    summary  = str(flat.get('summary', '')).lower()
    combined = edu_text + ' ' + summary

    if any(kw in combined for kw in ['phd', 'doctorate', 'ph.d']):
        return 100.0
    if any(kw in combined for kw in ["master's", 'masters', 'msc', 'm.tech', 'mba', 'm.s.']):
        return 85.0
    if any(kw in combined for kw in ["bachelor's", 'bachelors', 'b.tech', 'b.e.', 'b.sc', 'b.s.']):
        return 70.0
    if combined.strip():
        return 50.0
    return 30.0


def score_activity(flat: dict) -> float:
    score = 30.0
    if flat.get('linkedin_connected'):
        score += 25.0
    if flat.get('verified_email'):
        score += 20.0
    if flat.get('verified_phone'):
        score += 10.0
    try:
        score += float(flat.get('acceptance_rate', 0) or 0) * 15.0
    except (ValueError, TypeError):
        pass
    return min(score, 100.0)


def compute_composite_scores(candidates: list,
                              semantic_scores_normalized: np.ndarray,
                              jd_requirements: dict) -> list:
    from parser import flatten_candidate
    results = []

    for i, candidate in enumerate(candidates):
        flat = flatten_candidate(candidate)

        sem_score    = float(semantic_scores_normalized[i])
        skills_score = score_skills_match(flat, jd_requirements.get('required_skills', []))
        exp_score    = score_experience_match(flat, jd_requirements.get('experience_required'))
        edu_score    = score_education(flat)
        act_score    = score_activity(flat)

        composite = (
            WEIGHTS['semantic_similarity'] * sem_score +
            WEIGHTS['skills_match']        * skills_score +
            WEIGHTS['experience_match']    * exp_score +
            WEIGHTS['education_bonus']     * edu_score +
            WEIGHTS['activity_bonus']      * act_score
        )

        results.append({
            'candidate_id':     flat['candidate_id'],
            'name':             flat['name'],
            'current_title':    flat['current_title'],
            'current_company':  flat['current_company'],
            'years_experience': flat['years_of_experience'],
            'location':         flat['location'],
            'country':          flat['country'],
            'industry':         flat['current_industry'],
            'skills':           flat['skills_text'][:100],
            'education':        flat['education'][:100],
            'semantic_score':   round(sem_score, 2),
            'skills_score':     round(skills_score, 2),
            'experience_score': round(exp_score, 2),
            'education_score':  round(edu_score, 2),
            'activity_score':   round(act_score, 2),
            'composite_score':  round(composite, 2),
            'llm_explanation':  '',
        })

    return results