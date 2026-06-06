import os
import sys
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from parser import (load_candidates, load_job_description,
                    build_candidate_profile_text, extract_jd_requirements,
                    flatten_candidate)
from embedder import embed_texts, compute_similarity_scores, normalize_scores
from scorer import compute_composite_scores
from llm_reranker import llm_rerank_top_candidates

BASE_DIR        = os.path.join(os.path.dirname(__file__), '..')
CANDIDATES_FILE = os.path.join(BASE_DIR, 'data', 'candidates.jsonl')
JD_FILE         = os.path.join(BASE_DIR, 'data', 'job_description.txt')
OUTPUT_FILE     = os.path.join(BASE_DIR, 'output', 'ranked_candidates.csv')
CACHE_PATH      = os.path.join(BASE_DIR, 'data', 'candidate_embeddings.pkl')
TOP_N_EXPLAIN   = 10


def main():
    print("=" * 60)
    print("   AI CANDIDATE RANKING SYSTEM")
    print("=" * 60)

    print("\n[1/6] Loading data...")
    candidates = load_candidates(CANDIDATES_FILE)
    print(f"  Loaded {len(candidates)} candidates.")
    jd_text = load_job_description(JD_FILE)
    print(f"  Loaded job description ({len(jd_text)} chars).")

    print("\n[2/6] Parsing job description...")
    jd_req = extract_jd_requirements(jd_text)
    print(f"  Role: {jd_req['role_title']}")
    print(f"  Experience needed: {jd_req['experience_required']} years")
    print(f"  Skills: {', '.join(jd_req['required_skills'][:8])}")

    print("\n[3/6] Building candidate profiles...")
    candidate_texts = [build_candidate_profile_text(c) for c in candidates]
    print(f"  Built {len(candidate_texts)} profiles.")

    print("\n[4/6] Generating embeddings...")
    jd_embedding         = embed_texts([jd_text])[0]
    candidate_embeddings = embed_texts(candidate_texts, cache_path=CACHE_PATH)

    print("\n[5/6] Scoring candidates...")
    raw_sim  = compute_similarity_scores(jd_embedding, candidate_embeddings)
    norm_sim = normalize_scores(raw_sim)
    scored   = compute_composite_scores(candidates, norm_sim, jd_req)
    scored.sort(key=lambda x: x['composite_score'], reverse=True)
    for i, c in enumerate(scored):
        c['rank'] = i + 1

    print("\n[6/6] Adding explanations...")
    scored = llm_rerank_top_candidates(scored, jd_text, TOP_N_EXPLAIN)

    os.makedirs(os.path.join(BASE_DIR, 'output'), exist_ok=True)
    df = pd.DataFrame(scored)
    cols = ['rank', 'candidate_id', 'name', 'current_title', 'current_company',
            'years_experience', 'location', 'country', 'industry',
            'composite_score', 'semantic_score', 'skills_score',
            'experience_score', 'education_score', 'activity_score',
            'llm_explanation']
    df = df[[c for c in cols if c in df.columns]]
    df.to_csv(OUTPUT_FILE, index=False)

    print("\n" + "=" * 60)
    print("   TOP 10 CANDIDATES")
    print("=" * 60)
    for c in scored[:10]:
        print(f"\n#{c['rank']}  {c['name']}  |  {c['current_title']}")
        print(f"    Score: {c['composite_score']:.1f}/100  |  "
              f"Exp: {c['years_experience']}yrs  |  {c['location']}")
        print(f"    {c.get('llm_explanation','')}")

    print("\n" + "=" * 60)
    print(f"✅ DONE! Output saved to: output/ranked_candidates.csv")
    print("=" * 60)


if __name__ == '__main__':
    main()