import pandas as pd
import json
import re


def load_candidates(filepath):
    if filepath.endswith('.jsonl'):
        candidates = []
        with open(filepath, 'r', encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if line:
                    try:
                        candidates.append(json.loads(line))
                    except json.JSONDecodeError:
                        continue
        return candidates
    elif filepath.endswith('.json'):
        with open(filepath, 'r', encoding='utf-8') as f:
            data = json.load(f)
        return data if isinstance(data, list) else list(data.values())
    elif filepath.endswith('.csv'):
        return pd.read_csv(filepath).to_dict(orient='records')
    else:
        raise ValueError(f"Unsupported format: {filepath}")


def load_job_description(filepath_or_text):
    try:
        with open(filepath_or_text, 'r', encoding='utf-8') as f:
            return f.read()
    except (FileNotFoundError, OSError):
        return filepath_or_text


def flatten_candidate(candidate: dict) -> dict:
    """
    Flatten nested structure to top level.
    Structure: candidate.profile.years_of_experience etc.
    """
    flat = {}
    flat['candidate_id'] = candidate.get('candidate_id', '')

    # Profile is nested
    profile = candidate.get('profile', {})
    if not isinstance(profile, dict):
        profile = {}

    flat['name']               = profile.get('anonymized_name', 'Unknown')
    flat['headline']           = profile.get('headline', '')
    flat['summary']            = profile.get('summary', '')
    flat['location']           = profile.get('location', '')
    flat['country']            = profile.get('country', '')
    flat['years_of_experience']= profile.get('years_of_experience', 0) or 0
    flat['current_title']      = profile.get('current_title', '')
    flat['current_company']    = profile.get('current_company', '')
    flat['current_industry']   = profile.get('current_industry', '')
    flat['current_company_size']= profile.get('current_company_size', '')

    # Skills is top level list
    skills = candidate.get('skills', [])
    if isinstance(skills, list):
        flat['skills_text'] = ', '.join([
            s.get('name', str(s)) if isinstance(s, dict) else str(s)
            for s in skills
        ])
        flat['skills_list'] = [
            s.get('name', str(s)) if isinstance(s, dict) else str(s)
            for s in skills
        ]
    else:
        flat['skills_text'] = str(skills)
        flat['skills_list'] = []

    # Education top level
    education = candidate.get('education', [])
    if isinstance(education, list) and education:
        edu = education[0]
        if isinstance(edu, dict):
            flat['education'] = f"{edu.get('degree','')} {edu.get('field_of_study','')} {edu.get('institution','')}"
        else:
            flat['education'] = str(edu)
    else:
        flat['education'] = str(education)

    # Career history top level
    career = candidate.get('career_history', [])
    if isinstance(career, list) and career:
        flat['career_history_text'] = ' | '.join([
            f"{c.get('title','')} at {c.get('company','')}"
            for c in career if isinstance(c, dict)
        ])
    else:
        flat['career_history_text'] = ''

    # Certifications
    certs = candidate.get('certifications', [])
    if isinstance(certs, list):
        flat['certifications'] = ', '.join([
            c.get('name', str(c)) if isinstance(c, dict) else str(c)
            for c in certs
        ])
    else:
        flat['certifications'] = ''

    # Redrob signals (platform activity)
    redrob = candidate.get('redrob_signals', {})
    if isinstance(redrob, dict):
        flat['acceptance_rate']   = redrob.get('acceptance_rate', 0) or 0
        flat['verified_email']    = redrob.get('verified_email', False)
        flat['linkedin_connected']= redrob.get('linkedin_connected', False)
        flat['verified_phone']    = redrob.get('verified_phone', False)
    else:
        flat['acceptance_rate']    = 0
        flat['verified_email']     = False
        flat['linkedin_connected'] = False
        flat['verified_phone']     = False

    flat['_original'] = candidate
    return flat


def build_candidate_profile_text(candidate: dict) -> str:
    flat = flatten_candidate(candidate)
    parts = []

    if flat.get('name'):
        parts.append(f"Name: {flat['name']}")
    if flat.get('headline'):
        parts.append(f"Headline: {flat['headline']}")
    if flat.get('current_title'):
        parts.append(f"Current Title: {flat['current_title']}")
    if flat.get('current_company'):
        parts.append(f"Company: {flat['current_company']}")
    if flat.get('years_of_experience'):
        parts.append(f"Experience: {flat['years_of_experience']} years")
    if flat.get('current_industry'):
        parts.append(f"Industry: {flat['current_industry']}")
    if flat.get('skills_text'):
        parts.append(f"Skills: {flat['skills_text']}")
    if flat.get('education'):
        parts.append(f"Education: {flat['education']}")
    if flat.get('summary'):
        parts.append(f"Summary: {str(flat['summary'])[:600]}")
    if flat.get('career_history_text'):
        parts.append(f"Career: {flat['career_history_text'][:400]}")
    if flat.get('certifications'):
        parts.append(f"Certifications: {flat['certifications']}")
    if flat.get('location'):
        parts.append(f"Location: {flat['location']}, {flat['country']}")

    return '\n'.join(parts)


def extract_jd_requirements(jd_text: str) -> dict:
    requirements = {
        'full_text': jd_text,
        'required_skills': [],
        'experience_required': None,
        'role_title': None,
    }

    exp_match = re.search(
        r'(\d+)\+?\s*(?:to\s*\d+)?\s*years?\s*(?:of\s*)?(?:experience|exp)',
        jd_text, re.IGNORECASE
    )
    if exp_match:
        requirements['experience_required'] = int(exp_match.group(1))

    lines = jd_text.strip().split('\n')
    if lines:
        requirements['role_title'] = lines[0].strip()

    common_skills = [
        'python', 'java', 'javascript', 'sql', 'machine learning',
        'deep learning', 'nlp', 'data analysis', 'aws', 'azure', 'gcp',
        'docker', 'kubernetes', 'tensorflow', 'pytorch', 'pandas', 'spark',
        'communication', 'leadership', 'management', 'agile', 'scrum',
        'data science', 'artificial intelligence', 'llm', 'transformers',
        'embeddings', 'api', 'git', 'backend', 'data engineering',
        'kafka', 'airflow', 'cloud', 'react', 'node', 'mongodb',
        'postgresql', 'mysql', 'redis', 'elasticsearch'
    ]
    jd_lower = jd_text.lower()
    requirements['required_skills'] = [s for s in common_skills if s in jd_lower]
    return requirements