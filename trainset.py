import ast
import os
import pickle
import argparse
import difflib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel


def load_credits(path: str) -> pd.DataFrame:
	"""Load credits CSV and return DataFrame. Path may be absolute or relative."""
	if not os.path.exists(path):
		raise FileNotFoundError(f"Credits file not found: {path}")
	return pd.read_csv(path)


def parse_literal_list(text: str):
	"""Safely parse a string representation of a Python list/dict structure.
	Returns an empty list on parse errors.
	"""
	if pd.isna(text):
		return []
	try:
		return ast.literal_eval(text)
	except Exception:
		# some datasets contain JSON-like strings; try a fallback
		try:
			import json

			return json.loads(text)
		except Exception:
			return []


def get_top_cast_names(cast_list, top_n=3):
	"""Return top N cast member names (cleaned) from parsed cast list."""
	names = []
	for item in cast_list[:top_n]:
		if isinstance(item, dict) and item.get('name'):
			names.append(item['name'].replace(' ', '').lower())
	return names


def get_director(crew_list):
	"""Return director name (cleaned) from parsed crew list, or empty string."""
	for item in crew_list:
		if isinstance(item, dict) and item.get('job') == 'Director' and item.get('name'):
			return item['name'].replace(' ', '').lower()
	return ''


def create_soup(df: pd.DataFrame) -> pd.Series:
	"""Create a 'soup' text field combining cast and director for each movie."""
	soups = []
	for _, row in df.iterrows():
		cast_parsed = parse_literal_list(row.get('cast', ''))
		crew_parsed = parse_literal_list(row.get('crew', ''))
		cast_names = get_top_cast_names(cast_parsed, top_n=3)
		director = get_director(crew_parsed)
		# Combine into a single string; keep spaces between items so TF-IDF tokenizes
		parts = cast_names.copy()
		if director:
			parts.append(director)
		soups.append(' '.join(parts))
	return pd.Series(soups)


def build_and_save_features(df: pd.DataFrame, out_dir: str = '.'):
	os.makedirs(out_dir, exist_ok=True)
	# create soup
	df['soup'] = create_soup(df)

	# Vectorize
	tfidf = TfidfVectorizer(stop_words='english')
	tfidf_matrix = tfidf.fit_transform(df['soup'])

	# Compute cosine similarity (using linear_kernel for speed with TF-IDF)
	cosine_sim = linear_kernel(tfidf_matrix, tfidf_matrix)

	# Save artifacts
	with open(os.path.join(out_dir, 'tfidf_vectorizer.pkl'), 'wb') as f:
		pickle.dump(tfidf, f)
	# Save matrix as numpy .npy (could be large) and indices as pickle
	import numpy as np

	np.save(os.path.join(out_dir, 'cosine_sim.npy'), cosine_sim)
	with open(os.path.join(out_dir, 'indices.pkl'), 'wb') as f:
		# store mapping title -> index
		indices = pd.Series(df.index, index=df['title']).to_dict()
		pickle.dump(indices, f)

	print(f"Saved TF-IDF vectorizer, cosine matrix and indices to {os.path.abspath(out_dir)}")


def sample_recommendations(title: str, df: pd.DataFrame, cosine_sim, top_n=5):
	# Build reverse mapping
	indices = pd.Series(df.index, index=df['title'])
	if title not in indices:
		print(f"Title not found in dataset: {title}")
		return []
	idx = indices[title]
	sim_scores = list(enumerate(cosine_sim[idx]))
	sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)
	sim_scores = sim_scores[1: top_n + 1]
	movie_indices = [i[0] for i in sim_scores]
	return df['title'].iloc[movie_indices].tolist()


def find_best_title_match(query: str, df: pd.DataFrame):
	"""Try to find the best matching title in df for the user's query.
	Strategy: exact match -> case-insensitive -> substring -> difflib close matches.
	Returns the matched title string or None.
	"""
	if query in df['title'].values:
		return query
	# case-insensitive exact
	lower_map = {t.lower(): t for t in df['title'].values}
	qlower = query.lower()
	if qlower in lower_map:
		return lower_map[qlower]
	# substring match
	for t in df['title'].values:
		if qlower in t.lower():
			return t
	# fuzzy match using difflib
	choices = list(df['title'].values)
	matches = difflib.get_close_matches(query, choices, n=1, cutoff=0.6)
	if matches:
		return matches[0]
	return None


if __name__ == '__main__':
	parser = argparse.ArgumentParser(description='Build TF-IDF features from credits and show recommendations')
	parser.add_argument('--title', '-t', type=str, help='Movie title to get recommendations for (optional)')
	parser.add_argument('--top', type=int, default=15, help='Number of recommendations to show')
	parser.add_argument('--out', type=str, default='artifacts', help='Directory to write/read artifacts')
	args = parser.parse_args()

	# Path to the credits CSV in the workspace (adjust if needed)
	credits_path = 'tmdb_5000_credits.csv'

	try:
		credits = load_credits(credits_path)
	except FileNotFoundError as e:
		print(e)
		raise

	# Basic validation
	print("Credits columns:", credits.columns.tolist())
	if 'title' not in credits.columns:
		raise RuntimeError("Expected 'title' column in credits CSV")

	# Build features and save to ./artifacts (will create/overwrite)
	build_and_save_features(credits, out_dir=args.out)

	# Load saved cosine_sim to demonstrate recommendations
	import numpy as np

	cosine_sim = np.load(os.path.join(args.out, 'cosine_sim.npy'))

	# Determine which title to use
	if args.title:
		matched = find_best_title_match(args.title, credits)
		if matched is None:
			print(f"Could not find a close match for '{args.title}'. Try a different query.")
			# show some suggestions
			sample = credits['title'].sample(min(5, len(credits))).tolist()
			print('Here are a few titles from the dataset you can try:')
			for s in sample:
				print(' -', s)
		else:
			print(f"Using matched title: {matched}")
			recs = sample_recommendations(matched, credits, cosine_sim, top_n=args.top)
			print(f"Recommendations for: {matched}")
			for r in recs:
				print('  -', r)
	else:
		# Show example recommendations for the first title
		if len(credits) > 0:
			first_title = credits['title'].iloc[0]
			print(f"Sample recommendations for: {first_title}")
			recs = sample_recommendations(first_title, credits, cosine_sim, top_n=args.top)
			for r in recs:
				print('  -', r)