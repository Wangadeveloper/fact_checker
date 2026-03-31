"""
Fact-Checking Module
Extracts key claims from article and verifies against:
1. Trusted news RSS feeds (BBC, NPR, AP, CNN, Guardian)
2. Live internet search (Google)
No API key required
"""

import requests
from bs4 import BeautifulSoup
import nltk
from nltk.tokenize import sent_tokenize
import re
import time

# Download required NLTK data
nltk.download('punkt', quiet=True)
nltk.download('punkt_tab', quiet=True)
nltk.download('stopwords', quiet=True)

# ============================================================================
# TRUSTED NEWS SOURCES (RSS Feeds)
# ============================================================================

TRUSTED_SOURCES = {
    "BBC News": "http://feeds.bbci.co.uk/news/rss.xml",
    "NPR": "https://feeds.npr.org/1001/rss.xml",
    "AP News": "https://rsshub.app/apnews/topics/apf-topnews",
    "CNN": "http://rss.cnn.com/rss/edition.rss",
    "The Guardian": "https://www.theguardian.com/world/rss"
}

# ============================================================================
# STEP 1: EXTRACT KEY CLAIMS FROM ARTICLE
# ============================================================================

def extract_key_claims(text, max_claims=5):
    """
    Extract the most important sentences from the article
    These become our 'claims' to verify
    """
    if not text or len(text.strip()) < 50:
        return []

    sentences = sent_tokenize(text)

    meaningful = []
    for sent in sentences:
        sent = sent.strip()
        if len(sent.split()) >= 8 and len(sent) <= 300:
            meaningful.append(sent)

    def score_sentence(sent):
        score = 0
        if re.search(r'\d+', sent):
            score += 2
        caps = re.findall(r'\b[A-Z][a-z]+\b', sent)
        score += len(caps) * 0.5
        action_words = ['said', 'announced', 'confirmed', 'revealed',
                        'claimed', 'reported', 'stated', 'according',
                        'killed', 'arrested', 'elected', 'signed', 'launched']
        for word in action_words:
            if word.lower() in sent.lower():
                score += 1.5
        return score

    scored = sorted(meaningful, key=score_sentence, reverse=True)
    return scored[:max_claims]


# ============================================================================
# STEP 2A: FETCH HEADLINES FROM TRUSTED RSS SOURCES
# ============================================================================

def fetch_trusted_headlines():
    """
    Fetch recent headlines from trusted news RSS feeds
    Returns list of {title, source, link, description}
    """
    headlines = []
    headers = {'User-Agent': 'Mozilla/5.0 (compatible; NewsChecker/1.0)'}

    for source_name, rss_url in TRUSTED_SOURCES.items():
        try:
            response = requests.get(rss_url, headers=headers, timeout=8)
            if response.status_code == 200:
                soup = BeautifulSoup(response.content, 'xml')
                items = soup.find_all('item')[:15]

                for item in items:
                    title = item.find('title')
                    link = item.find('link')
                    desc = item.find('description')

                    if title:
                        headlines.append({
                            'title': title.get_text(strip=True),
                            'source': source_name,
                            'link': link.get_text(strip=True) if link else '',
                            'description': desc.get_text(strip=True) if desc else ''
                        })

        except Exception as e:
            print(f"  Could not fetch {source_name}: {e}")
            continue

        time.sleep(0.3)

    return headlines


# ============================================================================
# STEP 2B: SEARCH THE INTERNET FOR A CLAIM
# ============================================================================

def search_internet(query, num_results=5):
    """
    Search the internet for a claim using Google
    Returns list of {title, link, snippet, source}
    """
    try:
        headers = {
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) '
                          'AppleWebKit/537.36 (KHTML, like Gecko) '
                          'Chrome/120.0.0.0 Safari/537.36'
        }

        query_encoded = query.replace(' ', '+')
        url = f"https://www.google.com/search?q={query_encoded}&num={num_results}"

        response = requests.get(url, headers=headers, timeout=8)
        soup = BeautifulSoup(response.text, 'html.parser')

        results = []

        for g in soup.find_all('div', class_='g')[:num_results]:
            title_el = g.find('h3')
            link_el = g.find('a')
            snippet_el = g.find('div', class_=['VwiC3b', 'yXK7lf'])

            if title_el and link_el:
                results.append({
                    'title': title_el.get_text(strip=True),
                    'link': link_el.get('href', ''),
                    'snippet': snippet_el.get_text(strip=True) if snippet_el else '',
                    'source': 'Web Search'
                })

        return results

    except Exception as e:
        print(f"  Web search failed: {e}")
        return []


# ============================================================================
# STEP 3: COMPARE CLAIMS AGAINST HEADLINES + WEB
# ============================================================================

def extract_keywords(text):
    """Extract important keywords from text"""
    stop_words = {
        'the', 'a', 'an', 'and', 'or', 'but', 'in', 'on', 'at', 'to',
        'for', 'of', 'with', 'by', 'from', 'is', 'was', 'are', 'were',
        'be', 'been', 'being', 'have', 'has', 'had', 'do', 'does', 'did',
        'will', 'would', 'could', 'should', 'may', 'might', 'that', 'this',
        'it', 'he', 'she', 'they', 'we', 'you', 'i', 'said', 'says'
    }
    words = re.findall(r'\b[a-zA-Z]{3,}\b', text.lower())
    keywords = [w for w in words if w not in stop_words]
    return set(keywords)


def calculate_similarity(claim, headline):
    """
    Calculate how similar a claim is to a headline
    Uses keyword overlap + named entity bonus
    """
    claim_keywords = extract_keywords(claim)
    headline_keywords = extract_keywords(
        headline['title'] + ' ' + headline.get('description', '') + ' ' + headline.get('snippet', '')
    )

    if not claim_keywords or not headline_keywords:
        return 0

    intersection = claim_keywords & headline_keywords
    union = claim_keywords | headline_keywords
    base_score = len(intersection) / len(union) if union else 0

    claim_entities = set(re.findall(r'\b[A-Z][a-z]+\b', claim))
    headline_entities = set(re.findall(r'\b[A-Z][a-z]+\b', headline['title']))
    entity_matches = claim_entities & headline_entities
    entity_bonus = len(entity_matches) * 0.08

    return base_score + entity_bonus


def verify_claims(claims, headlines, similarity_threshold=0.10):
    """
    Check each claim against:
    1. Trusted RSS headlines
    2. Live internet search results
    Returns verification results
    """
    results = []

    for claim in claims:
        matches = []

        # --- Check against RSS headlines ---
        for headline in headlines:
            score = calculate_similarity(claim, headline)
            if score >= similarity_threshold:
                matches.append({
                    'source': headline['source'],
                    'headline': headline['title'],
                    'link': headline['link'],
                    'similarity': round(score, 3)
                })

        # --- Also search the internet for this claim ---
        print(f"  Searching web for: {claim[:60]}...")
        web_results = search_internet(claim[:100], num_results=5)

        for result in web_results:
            score = calculate_similarity(claim, {
                'title': result['title'],
                'description': result['snippet'],
                'snippet': result['snippet']
            })
            if score >= similarity_threshold:
                matches.append({
                    'source': f"Web: {result['title'][:40]}",
                    'headline': result['title'],
                    'link': result['link'],
                    'similarity': round(score, 3)
                })

        time.sleep(0.5)  # Be polite between searches

        # Sort by similarity score
        matches.sort(key=lambda x: x['similarity'], reverse=True)
        top_matches = matches[:3]

        # Determine verdict
        if len(top_matches) >= 2:
            verdict = "SUPPORTED"
            verdict_detail = f"Found {len(top_matches)} corroborating sources"
        elif len(top_matches) == 1:
            verdict = "PARTIALLY SUPPORTED"
            verdict_detail = "Found 1 related source"
        else:
            verdict = "UNVERIFIED"
            verdict_detail = "No matching sources found in trusted outlets or web search"

        results.append({
            'claim': claim,
            'verdict': verdict,
            'verdict_detail': verdict_detail,
            'matching_sources': top_matches
        })

    return results


# ============================================================================
# STEP 4: GENERATE OVERALL FACT-CHECK VERDICT
# ============================================================================

def generate_overall_verdict(claim_results):
    """
    Combine individual claim results into one overall verdict
    """
    if not claim_results:
        return {
            'verdict': 'UNVERIFIED',
            'verdict_class': 'uncertain',
            'summary': 'Could not extract claims to verify.',
            'supported': 0, 'partial': 0, 'unverified': 0, 'total': 0
        }

    supported = sum(1 for r in claim_results if r['verdict'] == 'SUPPORTED')
    partial = sum(1 for r in claim_results if r['verdict'] == 'PARTIALLY SUPPORTED')
    unverified = sum(1 for r in claim_results if r['verdict'] == 'UNVERIFIED')
    total = len(claim_results)

    support_ratio = (supported + partial * 0.5) / total

    if support_ratio >= 0.6:
        overall = 'SUPPORTED'
        verdict_class = 'real'
        summary = f"{supported} of {total} claims found in trusted sources and web search."
    elif support_ratio >= 0.3:
        overall = 'PARTIALLY SUPPORTED'
        verdict_class = 'uncertain'
        summary = f"Mixed results — {supported} supported, {unverified} unverified."
    else:
        overall = 'UNVERIFIED'
        verdict_class = 'fake'
        summary = "Could not verify claims against trusted sources or web search."

    return {
        'verdict': overall,
        'verdict_class': verdict_class,
        'summary': summary,
        'supported': supported,
        'partial': partial,
        'unverified': unverified,
        'total': total
    }


# ============================================================================
# MAIN FUNCTION - Called from app.py
# ============================================================================

def run_fact_check(article_text):
    """
    Full fact-checking pipeline
    Input: article text (string)
    Output: fact-check results (dict)
    """
    print("\n[FACT CHECKER] Starting fact-check...")

    # Step 1: Extract claims
    print("  Extracting key claims...")
    claims = extract_key_claims(article_text, max_claims=5)

    if not claims:
        return {
            'overall': {
                'verdict': 'UNVERIFIED',
                'verdict_class': 'uncertain',
                'summary': 'Article too short to extract claims.',
                'supported': 0, 'partial': 0, 'unverified': 0, 'total': 0
            },
            'claim_results': [],
            'sources_checked': list(TRUSTED_SOURCES.keys()) + ['Web Search'],
            'error': None
        }

    print(f"  Found {len(claims)} claims to verify")

    # Step 2: Fetch trusted RSS headlines
    print("  Fetching headlines from trusted sources...")
    headlines = fetch_trusted_headlines()
    print(f"  Fetched {len(headlines)} headlines from {len(TRUSTED_SOURCES)} sources")

    # Step 3: Verify claims (RSS + internet search)
    print("  Verifying claims against headlines and web...")
    claim_results = verify_claims(claims, headlines)

    # Step 4: Overall verdict
    overall = generate_overall_verdict(claim_results)

    print(f"  Fact-check complete! Verdict: {overall['verdict']}")

    return {
        'overall': overall,
        'claim_results': claim_results,
        'sources_checked': list(TRUSTED_SOURCES.keys()) + ['Web Search'],
        'error': None
    }


# ============================================================================
# TEST - Run this file directly to test
# ============================================================================

if __name__ == '__main__':
    test_article = """
   
    """

    print("=" * 60)
    print("FACT CHECKER - TEST RUN")
    print("=" * 60)

    results = run_fact_check(test_article)

    print(f"\nOverall Verdict: {results['overall']['verdict']}")
    print(f"Summary: {results['overall']['summary']}")
    print(f"\nClaim Results:")
    for i, r in enumerate(results['claim_results'], 1):
        print(f"\n  Claim {i}: {r['claim'][:80]}...")
        print(f"  Verdict: {r['verdict']}")
        if r['matching_sources']:
            print(f"  Found in: {r['matching_sources'][0]['source']}")

    print(f"\nSources checked: {', '.join(results['sources_checked'])}")
