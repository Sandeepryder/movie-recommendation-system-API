from fastapi import FastAPI, HTTPException, Query
from typing import List, Optional
import os
import json

app = FastAPI(title="Movie Recommendation API")


@app.get("/", tags=["health"])
def read_root():
    return {"status": "ok", "message": "Movie Recommendation API is running."}


# --- startup: load data and artifacts ---
ARTIFACT_DIR = os.environ.get('ARTIFACT_DIR', 'artifacts')
POSTERS_JSON = os.environ.get('POSTERS_JSON', 'posters.json')


def _load_context():
    # lazy-import trainset utilities to avoid running __main__ block
    try:
        import trainset as ts
    except Exception as e:
        raise RuntimeError(f"Failed to import trainset utilities: {e}")

    # load credits
    credits = ts.load_credits('tmdb_5000_credits.csv')

    # ensure artifacts exist
    cosine_path = os.path.join(ARTIFACT_DIR, 'cosine_sim.npy')
    if not os.path.exists(cosine_path):
        ts.build_and_save_features(credits, out_dir=ARTIFACT_DIR)

    import numpy as np
    cosine_sim = np.load(cosine_path)

    # load posters.json if exists
    posters = None
    if os.path.exists(POSTERS_JSON):
        with open(POSTERS_JSON, 'r', encoding='utf-8') as f:
            posters = json.load(f)

    return {
        'credits': credits,
        'cosine_sim': cosine_sim,
        'posters': posters,
        'trainset': ts,
    }


_CTX = None


def ctx():
    global _CTX
    if _CTX is None:
        _CTX = _load_context()
    return _CTX


@app.get('/titles', tags=["utility"])
def list_titles(q: Optional[str] = Query(None, description="Optional substring filter"), limit: int = 50):
    """List available movie titles. Optionally filter by substring."""
    credits = ctx()['credits']
    titles = credits['title'].astype(str)
    if q:
        qlow = q.lower()
        filtered = titles[titles.str.lower().str.contains(qlow, na=False)]
    else:
        filtered = titles
    return {'count': int(filtered.shape[0]), 'titles': filtered.head(limit).tolist()}


@app.get('/recommend', tags=["recommendation"])
def recommend(title: str = Query(..., description='Movie title to get recommendations for'), top: int = 5):
    """Return top-N recommended movie titles for a given movie title."""
    c = ctx()
    credits = c['credits']
    cosine_sim = c['cosine_sim']
    ts = c['trainset']

    matched = ts.find_best_title_match(title, credits)
    if not matched:
        raise HTTPException(status_code=404, detail=f"No close match found for '{title}'")
    recs = ts.sample_recommendations(matched, credits, cosine_sim, top_n=top)
    return {'query': title, 'matched': matched, 'recommendations': recs}


@app.get('/poster', tags=["utility"])
def poster(title: str = Query(..., description='Movie title to lookup poster for')):
    """Return poster URL for a movie if available in `posters.json`."""
    c = ctx()
    posters = c['posters']
    if posters is None:
        raise HTTPException(status_code=404, detail='posters.json not found in project root')

    # find best match using same logic as trainset
    import difflib
    titles = [p['name'] for p in posters]
    if title in titles:
        matched = title
    else:
        lower_map = {t.lower(): t for t in titles}
        q = title.lower()
        if q in lower_map:
            matched = lower_map[q]
        else:
            substr = next((t for t in titles if q in t.lower()), None)
            if substr:
                matched = substr
            else:
                matches = difflib.get_close_matches(title, titles, n=1, cutoff=0.6)
                matched = matches[0] if matches else None

    if not matched:
        raise HTTPException(status_code=404, detail=f"No close match found for '{title}' in posters.json")

    rec = next((p for p in posters if p['name'] == matched), None)
    if not rec or not rec.get('poster'):
        raise HTTPException(status_code=404, detail=f"No poster URL available for '{matched}'")

    return {'query': title, 'matched': matched, 'poster': rec.get('poster')}
