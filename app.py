import streamlit as st
import pandas as pd
import numpy as np
import pickle
import json
import scipy.sparse as sp
from sklearn.metrics.pairwise import cosine_similarity
from rapidfuzz import process, fuzz

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="BookMind — AI Book Recommender",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Playfair+Display:wght@400;600;700&family=DM+Sans:wght@300;400;500&display=swap');

:root {
    --bg:        #0f0e17;
    --surface:   #1a1825;
    --border:    #2e2b3d;
    --accent:    #e8c547;
    --accent2:   #a78bfa;
    --text:      #fffffe;
    --muted:     #8b8a99;
    --card:      #201e2e;
    --green:     #4ade80;
    --red:       #f87171;
}

html, body, [data-testid="stAppViewContainer"] {
    background-color: var(--bg) !important;
    color: var(--text) !important;
    font-family: 'DM Sans', sans-serif;
}

[data-testid="stHeader"] { background: transparent !important; }
[data-testid="stSidebar"] { background: var(--surface) !important; }

h1, h2, h3 { font-family: 'Playfair Display', serif !important; color: var(--text) !important; }

/* Hero */
.hero {
    text-align: center;
    padding: 3rem 2rem 2rem;
    background: radial-gradient(ellipse at 50% 0%, rgba(167,139,250,0.15) 0%, transparent 70%);
    border-bottom: 1px solid var(--border);
    margin-bottom: 2rem;
}
.hero-title {
    font-family: 'Playfair Display', serif;
    font-size: 3.2rem;
    font-weight: 700;
    color: var(--text);
    margin: 0;
    line-height: 1.1;
}
.hero-title span { color: var(--accent); }
.hero-sub {
    font-size: 1rem;
    color: var(--muted);
    margin-top: 0.5rem;
    font-weight: 300;
    letter-spacing: 0.05em;
}

/* Input area */
.input-card {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 16px;
    padding: 1.5rem 2rem;
    margin-bottom: 1.5rem;
}
.section-label {
    font-size: 0.75rem;
    font-weight: 500;
    letter-spacing: 0.12em;
    text-transform: uppercase;
    color: var(--accent);
    margin-bottom: 0.5rem;
}

/* Match pills */
.match-pill {
    display: inline-block;
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 999px;
    padding: 0.3rem 1rem;
    font-size: 0.85rem;
    color: var(--text);
    margin: 0.25rem;
    cursor: pointer;
}
.match-pill-selected {
    border-color: var(--accent);
    color: var(--accent);
    background: rgba(232,197,71,0.08);
}

/* Book cards */
.book-card {
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 14px;
    padding: 1.2rem;
    height: 100%;
    transition: border-color 0.2s;
    position: relative;
    overflow: hidden;
}
.book-card:hover { border-color: var(--accent2); }
.book-card::before {
    content: '';
    position: absolute;
    top: 0; left: 0; right: 0;
    height: 3px;
    background: linear-gradient(90deg, var(--accent), var(--accent2));
    opacity: 0;
    transition: opacity 0.2s;
}
.book-card:hover::before { opacity: 1; }

.book-rank {
    font-size: 0.7rem;
    font-weight: 500;
    letter-spacing: 0.1em;
    text-transform: uppercase;
    color: var(--muted);
    margin-bottom: 0.5rem;
}
.book-title {
    font-family: 'Playfair Display', serif;
    font-size: 1rem;
    font-weight: 600;
    color: var(--text);
    line-height: 1.3;
    margin-bottom: 0.3rem;
}
.book-author {
    font-size: 0.8rem;
    color: var(--muted);
    margin-bottom: 0.8rem;
}
.book-cover {
    width: 100%;
    border-radius: 8px;
    margin-bottom: 0.8rem;
    aspect-ratio: 2/3;
    object-fit: cover;
    background: var(--border);
}
.star { color: var(--accent); font-size: 0.85rem; }
.score-bar-bg {
    background: var(--border);
    border-radius: 999px;
    height: 4px;
    margin-top: 4px;
    overflow: hidden;
}
.score-bar {
    height: 4px;
    border-radius: 999px;
    background: linear-gradient(90deg, var(--accent), var(--accent2));
}
.signal-label {
    font-size: 0.72rem;
    color: var(--muted);
    display: flex;
    justify-content: space-between;
    margin-top: 0.6rem;
}

/* Badges */
.badge {
    display: inline-block;
    font-size: 0.7rem;
    font-weight: 500;
    padding: 0.15rem 0.5rem;
    border-radius: 999px;
    letter-spacing: 0.05em;
}
.badge-hybrid { background: rgba(232,197,71,0.15); color: var(--accent); border: 1px solid rgba(232,197,71,0.3); }
.badge-content { background: rgba(167,139,250,0.15); color: var(--accent2); border: 1px solid rgba(167,139,250,0.3); }
.badge-cf { background: rgba(74,222,128,0.12); color: var(--green); border: 1px solid rgba(74,222,128,0.3); }

/* Alert boxes */
.alert-info {
    background: rgba(167,139,250,0.08);
    border-left: 3px solid var(--accent2);
    border-radius: 8px;
    padding: 0.8rem 1rem;
    font-size: 0.88rem;
    color: var(--text);
    margin: 0.5rem 0;
}
.alert-warn {
    background: rgba(232,197,71,0.08);
    border-left: 3px solid var(--accent);
    border-radius: 8px;
    padding: 0.8rem 1rem;
    font-size: 0.88rem;
    color: var(--text);
    margin: 0.5rem 0;
}

/* Streamlit overrides */
.stTextInput > div > div > input {
    background: var(--bg) !important;
    border: 1px solid var(--border) !important;
    border-radius: 10px !important;
    color: var(--text) !important;
    font-family: 'DM Sans', sans-serif !important;
    padding: 0.6rem 1rem !important;
}
.stTextInput > div > div > input:focus {
    border-color: var(--accent) !important;
    box-shadow: 0 0 0 2px rgba(232,197,71,0.2) !important;
}
.stButton > button {
    background: var(--accent) !important;
    color: var(--bg) !important;
    border: none !important;
    border-radius: 10px !important;
    font-family: 'DM Sans', sans-serif !important;
    font-weight: 500 !important;
    padding: 0.5rem 1.5rem !important;
    transition: opacity 0.2s !important;
}
.stButton > button:hover { opacity: 0.85 !important; }
div[data-testid="stHorizontalBlock"] { gap: 1rem; }
.stSelectbox > div > div {
    background: var(--bg) !important;
    border-color: var(--border) !important;
    color: var(--text) !important;
    border-radius: 10px !important;
}
hr { border-color: var(--border) !important; }
</style>
""", unsafe_allow_html=True)


# ── Load artifacts ─────────────────────────────────────────────────────────────
@st.cache_resource
def load_artifacts():
    with open('svdpp_model.pkl', 'rb') as f:
        svdpp_model = pickle.load(f)
    with open('surprise_trainset.pkl', 'rb') as f:
        trainset = pickle.load(f)
    svdpp_model.trainset = trainset

    with open('tfidf_vectorizer.pkl', 'rb') as f:
        tfidf = pickle.load(f)
    tfidf_matrix = sp.load_npz('tfidf_matrix.npz')

    ratings   = pd.read_csv('ratings.csv')
    books     = pd.read_csv('books.csv')
    to_read   = pd.read_csv('to_read.csv')
    book_tags = pd.read_csv('book_tags.csv')
    tags_df   = pd.read_csv('tags.csv')
    book_tag_strings = pd.read_csv('book_tag_strings.csv')

    tfidf_book_idx = {int(bid): i for i, bid in enumerate(book_tag_strings['book_id'])}
    tfidf_idx_book = {i: int(bid) for bid, i in tfidf_book_idx.items()}

    # Build to_read set
    to_read_set = set(zip(to_read['user_id'], to_read['book_id']))

    # Fuzzy search index — combine title + author for each book
    books['search_string'] = books['title'].fillna('') + ' — ' + books['authors'].fillna('')
    search_index = dict(zip(books['search_string'], books['book_id']))

    return {
        'svdpp_model':     svdpp_model,
        'trainset':        trainset,
        'tfidf':           tfidf,
        'tfidf_matrix':    tfidf_matrix,
        'tfidf_book_idx':  tfidf_book_idx,
        'tfidf_idx_book':  tfidf_idx_book,
        'ratings':         ratings,
        'books':           books,
        'to_read_set':     to_read_set,
        'search_index':    search_index,
        'book_tag_strings': book_tag_strings,
    }


@st.cache_data
def get_popular_books(_ratings, min_ratings=100):
    counts = _ratings['book_id'].value_counts()
    return set(counts[counts >= min_ratings].index)


# ── Core functions ─────────────────────────────────────────────────────────────
def fuzzy_search(query, search_index, limit=5, threshold=50):
    """Return top fuzzy matches above threshold."""
    results = process.extract(
        query,
        list(search_index.keys()),
        scorer=fuzz.WRatio,
        limit=limit
    )
    return [(name, score, search_index[name])
            for name, score, _ in results if score >= threshold]


def predict_svdpp(svdpp_model, user_id, book_id):
    pred = svdpp_model.predict(int(user_id), int(book_id))
    return (pred.est - 1) / 4


def content_score(tfidf_matrix, tfidf_book_idx, profile_book_ids, target_book_id):
    if target_book_id not in tfidf_book_idx:
        return 0.0
    valid = [b for b in profile_book_ids if b in tfidf_book_idx]
    if not valid:
        return 0.0
    profile_idx = [tfidf_book_idx[b] for b in valid]
    profile_vec = np.asarray(tfidf_matrix[profile_idx].mean(axis=0)).reshape(1, -1)
    target_vec  = np.asarray(tfidf_matrix[tfidf_book_idx[target_book_id]].todense()).reshape(1, -1)
    return float(cosine_similarity(profile_vec, target_vec)[0, 0])


def find_nearest_user(ratings, confirmed_book_ids, top_n=5):
    """Find the user who rated the most confirmed books highly."""
    relevant = ratings[
        ratings['book_id'].isin(confirmed_book_ids) &
        (ratings['rating'] >= 4)
    ]
    if relevant.empty:
        return None
    counts = relevant.groupby('user_id').size()
    return int(counts.idxmax())


def hybrid_recommend(artifacts, user_id, profile_book_ids, n_recs=10,
                     candidate_pool=500, W_CF=0.20, W_CB=0.70, W_IMP=0.10):
    """Generate top-N hybrid recommendations."""
    svdpp_model  = artifacts['svdpp_model']
    tfidf_matrix = artifacts['tfidf_matrix']
    tfidf_book_idx = artifacts['tfidf_book_idx']
    to_read_set  = artifacts['to_read_set']
    ratings      = artifacts['ratings']
    books        = artifacts['books']

    popular_books = get_popular_books(ratings)
    already_rated = set(int(b) for b in
                        ratings[ratings['user_id'] == user_id]['book_id'])
    already_rated.update(int(b) for b in profile_book_ids)

    candidates = [int(b) for b in popular_books if int(b) not in already_rated]

    # Step 1 — SVD++ score all candidates
    cf_scores = []
    for book_id in candidates[:candidate_pool]:
        cf = predict_svdpp(svdpp_model, user_id, book_id)
        cf_scores.append((book_id, cf))
    cf_scores.sort(key=lambda x: x[1], reverse=True)

    # Step 2 — re-rank top 50 with content + implicit
    results = []
    for book_id, cf_score in cf_scores[:50]:
        cb  = content_score(tfidf_matrix, tfidf_book_idx, profile_book_ids, book_id)
        imp = 1.0 if (user_id, book_id) in to_read_set else 0.0
        final = W_CF * cf_score + W_CB * cb + W_IMP * imp
        results.append({
            'book_id':   book_id,
            'score':     final,
            'cf_score':  cf_score,
            'cb_score':  cb,
            'imp_score': imp,
        })

    results.sort(key=lambda x: x['score'], reverse=True)
    top = pd.DataFrame(results[:n_recs])
    return top.merge(
        books[['book_id', 'title', 'authors', 'average_rating',
               'image_url', 'small_image_url']],
        on='book_id'
    )


def content_only_recommend(artifacts, profile_book_ids, n_recs=10):
    """Pure content-based fallback when no user match found."""
    tfidf_matrix   = artifacts['tfidf_matrix']
    tfidf_book_idx = artifacts['tfidf_book_idx']
    tfidf_idx_book = artifacts['tfidf_idx_book']
    books          = artifacts['books']

    valid = [b for b in profile_book_ids if b in tfidf_book_idx]
    if not valid:
        return pd.DataFrame()

    profile_idx = [tfidf_book_idx[b] for b in valid]
    profile_vec = np.asarray(tfidf_matrix[profile_idx].mean(axis=0)).reshape(1, -1)
    sims        = cosine_similarity(profile_vec, tfidf_matrix).flatten()

    exclude = set(profile_book_ids)
    top_idxs = [i for i in np.argsort(sims)[::-1] if tfidf_idx_book[i] not in exclude][:n_recs]
    top_ids  = [tfidf_idx_book[i] for i in top_idxs]
    top_sims = [sims[i] for i in top_idxs]

    recs = books[books['book_id'].isin(top_ids)][
        ['book_id', 'title', 'authors', 'average_rating', 'image_url']
    ].copy()
    sim_map = dict(zip(top_ids, top_sims))
    recs['score']    = recs['book_id'].map(sim_map)
    recs['cf_score'] = np.nan
    recs['cb_score'] = recs['score']
    recs['imp_score'] = 0.0
    return recs.sort_values('score', ascending=False)


def render_book_card(row, rank, mode='hybrid'):
    badge = {
        'hybrid':  '<span class="badge badge-hybrid">Hybrid</span>',
        'content': '<span class="badge badge-content">Content</span>',
        'cf':      '<span class="badge badge-cf">CF Only</span>',
    }.get(mode, '')

    stars = '★' * round(float(row.get('average_rating', 3)))
    score = float(row['score'])
    cf    = row.get('cf_score', None)
    cb    = row.get('cb_score', 0.0)
    img   = row.get('image_url', '') or row.get('small_image_url', '')

    cf_bar = ''
    if pd.notna(cf):
        cf_bar = f"""
        <div class="signal-label"><span>CF</span><span>{cf:.2f}</span></div>
        <div class="score-bar-bg"><div class="score-bar" style="width:{cf*100:.0f}%"></div></div>
        """

    cb_bar = f"""
    <div class="signal-label"><span>Content</span><span>{cb:.2f}</span></div>
    <div class="score-bar-bg"><div class="score-bar" style="width:{min(cb*5,1)*100:.0f}%"></div></div>
    """

    img_html = f'<img src="{img}" class="book-cover">' if img else \
               '<div class="book-cover" style="background:var(--border);display:flex;align-items:center;justify-content:center;font-size:2rem;">📖</div>'

    return f"""
    <div class="book-card">
        <div class="book-rank">#{rank} &nbsp; {badge}</div>
        {img_html}
        <div class="book-title">{row['title']}</div>
        <div class="book-author">{row['authors']}</div>
        <div class="star">{stars} <span style="color:var(--muted);font-size:0.8rem">{row.get('average_rating','')}</span></div>
        {cf_bar}
        {cb_bar}
        <div class="signal-label"><span>Score</span><span style="color:var(--accent);font-weight:500">{score:.3f}</span></div>
    </div>
    """


# ── Main App ───────────────────────────────────────────────────────────────────
def main():
    # Hero
    st.markdown("""
    <div class="hero">
        <h1 class="hero-title">Book<span>Mind</span></h1>
        <p class="hero-sub">AI-powered book recommendations &nbsp;·&nbsp; Hybrid collaborative + content filtering</p>
    </div>
    """, unsafe_allow_html=True)

    # Load
    with st.spinner('Loading model...'):
        try:
            artifacts = load_artifacts()
        except Exception as e:
            st.error(f'Could not load model artifacts: {e}')
            st.info('Make sure all .pkl, .npz, and .csv files are in the same directory as app.py')
            return

    search_index = artifacts['search_index']

    # ── Session state ──────────────────────────────────────────────────────────
    if 'confirmed_books' not in st.session_state:
        st.session_state.confirmed_books = []   # list of (title, book_id)
    if 'recommendations' not in st.session_state:
        st.session_state.recommendations = None
    if 'rec_mode' not in st.session_state:
        st.session_state.rec_mode = None

    # ── Step 1: Book input ─────────────────────────────────────────────────────
    st.markdown('<div class="input-card">', unsafe_allow_html=True)
    st.markdown('<div class="section-label">Step 1 — Tell us what you\'ve enjoyed</div>', unsafe_allow_html=True)
    st.markdown('Enter book titles or author names you love. Typos are fine — we\'ll find the closest match.', unsafe_allow_html=False)

    col_input, col_btn = st.columns([4, 1])
    with col_input:
        query = st.text_input(
            'Book title or author',
            placeholder='e.g. Hunger Games, Scot Fitzgerald, Harry Potter...',
            label_visibility='collapsed',
            key='search_input'
        )
    with col_btn:
        search_clicked = st.button('Search', use_container_width=True)

    # Fuzzy search results
    if query and (search_clicked or query):
        matches = fuzzy_search(query, search_index, limit=5, threshold=45)
        if matches:
            st.markdown('<div class="section-label" style="margin-top:1rem">Best matches — click to add</div>', unsafe_allow_html=True)
            cols = st.columns(min(len(matches), 5))
            for i, (name, score, book_id) in enumerate(matches):
                with cols[i]:
                    already = any(b[1] == book_id for b in st.session_state.confirmed_books)
                    label = name.split(' — ')[0][:35]  # title only, truncated
                    label = f'✓ {label}' if already else label
                    if st.button(
                        label,
                        key=f'match_{book_id}',
                        use_container_width=True,
                        disabled=already
                    ):
                        if not already and len(st.session_state.confirmed_books) < 10:
                            st.session_state.confirmed_books.append((name, book_id))
                            st.session_state.recommendations = None
                            st.rerun()
        else:
            st.markdown('<div class="alert-warn">No close matches found. Try a different title or author name.</div>', unsafe_allow_html=True)

    st.markdown('</div>', unsafe_allow_html=True)

    # ── Confirmed books list ───────────────────────────────────────────────────
    if st.session_state.confirmed_books:
        st.markdown('<div class="section-label">Your reading profile</div>', unsafe_allow_html=True)
        cols = st.columns([5, 1] * min(len(st.session_state.confirmed_books), 3))
        books_to_remove = []
        for i, (name, bid) in enumerate(st.session_state.confirmed_books):
            col_idx = (i % 3) * 2
            with cols[col_idx]:
                title = name.split(' — ')[0]
                author = name.split(' — ')[1] if ' — ' in name else ''
                st.markdown(f'**{title}** &nbsp; <span style="color:var(--muted);font-size:0.85rem">{author}</span>', unsafe_allow_html=True)
            with cols[col_idx + 1]:
                if st.button('✕', key=f'remove_{bid}', use_container_width=True):
                    books_to_remove.append((name, bid))

        for item in books_to_remove:
            st.session_state.confirmed_books.remove(item)
            st.session_state.recommendations = None
            st.rerun()

        st.markdown('---')

        # ── Step 2: Generate recommendations ──────────────────────────────────
        col_rec, col_n = st.columns([3, 1])
        with col_n:
            n_recs = st.selectbox('# recommendations', [5, 10, 15, 20], index=1,
                                  label_visibility='visible')
        with col_rec:
            if st.button('✨  Get Recommendations', use_container_width=True):
                profile_ids = [int(bid) for _, bid in st.session_state.confirmed_books]

                with st.spinner('Finding your next reads...'):
                    # Find nearest user
                    nearest_user = find_nearest_user(
                        artifacts['ratings'], profile_ids
                    )

                    if nearest_user is not None:
                        recs = hybrid_recommend(
                            artifacts, nearest_user, profile_ids, n_recs=n_recs
                        )
                        st.session_state.rec_mode = 'hybrid'
                    else:
                        # Fallback to content-only
                        recs = content_only_recommend(artifacts, profile_ids, n_recs=n_recs)
                        st.session_state.rec_mode = 'content'

                    st.session_state.recommendations = recs
                st.rerun()

    # ── Step 3: Display recommendations ───────────────────────────────────────
    if st.session_state.recommendations is not None:
        recs = st.session_state.recommendations
        mode = st.session_state.rec_mode

        st.markdown('<br>', unsafe_allow_html=True)

        if mode == 'hybrid':
            st.markdown('<div class="alert-info">✦ Hybrid recommendations — collaborative filtering + content similarity + implicit signal</div>', unsafe_allow_html=True)
        else:
            st.markdown('<div class="alert-warn">⚡ Content-based recommendations — no matching user found, using tag similarity only</div>', unsafe_allow_html=True)

        st.markdown('<br>', unsafe_allow_html=True)

        # Display in rows of 5
        n_cols = 5
        rows   = [recs.iloc[i:i+n_cols] for i in range(0, len(recs), n_cols)]
        for row_df in rows:
            cols = st.columns(n_cols)
            for j, (_, book_row) in enumerate(row_df.iterrows()):
                rank = list(recs.index).index(book_row.name) + 1
                with cols[j]:
                    st.markdown(render_book_card(book_row, rank, mode), unsafe_allow_html=True)
            st.markdown('<br>', unsafe_allow_html=True)

        # Score explanation
        with st.expander('How scores are calculated'):
            st.markdown("""
            Each candidate book receives three scores, combined as a weighted sum:

            | Signal | Weight | Description |
            |--------|--------|-------------|
            | **CF (collaborative)** | 0.20 | SVD++ predicted rating scaled to [0,1] — based on users with similar taste |
            | **Content** | 0.70 | Cosine similarity between book tags and your reading profile |
            | **Implicit** | 0.10 | 1.0 if the matched user has bookmarked this book, else 0.0 |

            The top 500 candidates are first scored by SVD++, then the top 50 are re-ranked
            using the content and implicit signals. Weights were tuned by maximising NDCG@10
            on a held-out test set of 200 users — content dominates because Goodreads users
            tend to discover books through genre/tag-based browsing, making tag similarity
            a strong predictor of future reads.
            """)

        if st.button('🔄  Clear & Start Over'):
            st.session_state.confirmed_books  = []
            st.session_state.recommendations  = None
            st.session_state.rec_mode         = None
            st.rerun()

    elif not st.session_state.confirmed_books:
        # Empty state hint
        st.markdown("""
        <div style="text-align:center;padding:3rem;color:var(--muted);">
            <div style="font-size:3rem;margin-bottom:1rem">📚</div>
            <div style="font-family:'Playfair Display',serif;font-size:1.2rem;color:var(--text)">
                Start by searching for books you love
            </div>
            <div style="font-size:0.9rem;margin-top:0.5rem">
                Add 2–5 titles to build your reading profile
            </div>
        </div>
        """, unsafe_allow_html=True)


if __name__ == '__main__':
    main()
