# Movie prediction / feature builder

This repository contains a small pipeline to build TF-IDF features for movie recommendation using the `tmdb_5000_credits.csv` file.

What `trainset.py` does

- Reads `tmdb_5000_credits.csv` (expects columns: `movie_id`, `title`, `cast`, `crew`).
- Parses the `cast` and `crew` fields (they are string representations of lists/dicts).
- Extracts top 3 cast names and the director, creates a combined `soup` text.
- Vectorizes `soup` with `TfidfVectorizer`.
- Computes cosine similarity between movies and saves artifacts into `artifacts/`:
  - `tfidf_vectorizer.pkl` (pickled TfidfVectorizer)
  - `cosine_sim.npy` (numpy array of cosine similarities)
  - `indices.pkl` (pickled mapping title -> index)
- Prints a small sample of recommendations for the first movie in the dataset.

How to run

1. (Optional) Create and activate a Python virtual environment. On Windows (cmd.exe):

```
python -m venv Env
Env\Scripts\activate.bat
```

2. Install requirements:

```
pip install -r requirements.txt
```

3. Place `tmdb_5000_credits.csv` in the repository root (it looks for that filename by default), then run:

```
python trainset.py
```

Outputs

- `artifacts/` directory with `tfidf_vectorizer.pkl`, `cosine_sim.npy`, and `indices.pkl`.
- A printed sample of recommendations in the terminal.

Notes / next steps

- If you also have `tmdb_5000_movies.csv` (with popularity/revenue), we can extend this to a supervised regression/classification task to predict popularity or box-office success.
- For a production recommender, consider using sparse storage for similarity or an approximate nearest-neighbor index for scalability.
