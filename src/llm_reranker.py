def generate_rule_based_explanation(candidate: dict, rank: int) -> str:
    skills = candidate.get('skills', '')
    if isinstance(skills, list):
        skills = ', '.join([str(s) for s in skills[:3]])

    exp   = candidate.get('years_experience', candidate.get('years_of_experience', 'several'))
    title = candidate.get('current_title', 'professional')
    loc   = candidate.get('location', '')
    ind   = candidate.get('industry', '')

    return (
        f"Ranked #{rank} based on strong semantic and skills alignment. "
        f"{title} with {exp} years experience"
        f"{' in ' + ind if ind else ''}. "
        f"Profile demonstrates high relevance to the role requirements."
    )


def llm_rerank_top_candidates(candidates_ranked: list,
                               jd_text: str,
                               top_n: int = 10) -> list:
    print(f"  Generating explanations for top {top_n} candidates...")
    for i in range(min(top_n, len(candidates_ranked))):
        candidates_ranked[i]['llm_explanation'] = generate_rule_based_explanation(
            candidates_ranked[i], rank=i + 1
        )
    for i in range(top_n, len(candidates_ranked)):
        candidates_ranked[i]['llm_explanation'] = ''
    print("  Done!")
    return candidates_ranked