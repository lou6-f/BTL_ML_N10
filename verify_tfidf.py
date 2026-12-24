"""Audit the vocabulary boundary without modifying the training artifacts."""
from collections import Counter
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from advanced import DOMAINS, shared_tfidf, make_tfidf, DATA_PROCESSED

for domain in DOMAINS:
    train, test = [pd.read_csv(DATA_PROCESSED / f"{domain}_{part}.csv",
                               keep_default_na=False) for part in ("train", "test")]
    saved = shared_tfidf(domain, train.review_text)
    fresh = make_tfidf().fit(train.review_text)
    counter = CountVectorizer(ngram_range=(1, 2), min_df=2)
    matrix = counter.fit_transform(train.review_text)
    counts = dict(zip(counter.get_feature_names_out(), matrix.sum(axis=0).A1))
    predictions = []
    for name, vectorizer, other in [('notebook03', saved, fresh), ('local', fresh, saved)]:
        diff = set(vectorizer.vocabulary_) - set(other.vocabulary_)
        model = LogisticRegression(C=10, max_iter=2000, random_state=42)
        model.fit(vectorizer.transform(train.review_text), train.sentiment)
        pred = model.predict(vectorizer.transform(test.review_text))
        predictions.append(pred)
        print(domain, name, 'term frequency: count', Counter(int(counts[t]) for t in diff),
              'Macro-F1', f1_score(test.sentiment, pred, average='macro'))
    print('Different predictions:', (predictions[0] != predictions[1]).sum())
