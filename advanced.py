"""Compare representations on fixed splits and evaluate cross-domain transfer."""
from urllib.request import urlretrieve
import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from src.preprocessing import DATA_PROCESSED, PROJECT_ROOT, make_tfidf

DOMAINS = ('amazon', 'clothing')
ENCODER = 'sentence-transformers/all-MiniLM-L6-v2'
CACHE = PROJECT_ROOT / '.cache' / 'mini'


def encode(texts, batch_size=32):
    import onnxruntime as ort
    from tokenizers import Tokenizer
    CACHE.mkdir(parents=True, exist_ok=True)
    for filename, remote in [('model.onnx', 'onnx/model_quint8_avx2.onnx'),
                             ('tokenizer.json', 'tokenizer.json')]:
        target = CACHE / filename
        if not target.exists():
            partial = target.with_suffix('.part')
            urlretrieve(f'https://huggingface.co/{ENCODER}/resolve/main/{remote}', partial)
            partial.replace(target)
    tokenizer = Tokenizer.from_file(str(CACHE / 'tokenizer.json'))
    tokenizer.enable_truncation(max_length=256)
    tokenizer.enable_padding()
    options = ort.SessionOptions()
    options.intra_op_num_threads = 3
    session = ort.InferenceSession(str(CACHE / 'model.onnx'), options,
                                   providers=['CPUExecutionProvider'])
    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
    vectors = np.empty((len(texts), 384), dtype=np.float32)
    for start in range(0, len(order), batch_size):
        ids = order[start:start + batch_size]
        batch = tokenizer.encode_batch([texts[i] for i in ids])
        inputs = {name: np.asarray([getattr(e, field) for e in batch], dtype=np.int64)
                  for name, field in [('input_ids', 'ids'), ('attention_mask', 'attention_mask'),
                                      ('token_type_ids', 'type_ids')]}
        hidden = session.run(None, inputs)[0]
        mask = inputs['attention_mask'][..., None].astype(np.float32)
        mean = (hidden * mask).sum(axis=1) / mask.sum(axis=1)
        vectors[ids] = mean / np.maximum(np.linalg.norm(mean, axis=1, keepdims=True), 1e-12)
        if start % 1024 == 0:
            print(start, '/', len(order), flush=True)
    return vectors


def scores(y, pred):
    precision, recall, f1, _ = precision_recall_fscore_support(
        y, pred, average='macro', labels=[0, 1, 2], zero_division=0)
    return dict(accuracy=accuracy_score(y, pred), precision=precision, recall=recall, macro_f1=f1)


def shared_tfidf(source, texts):
    # Preserve notebook 03's exact term indices at the max_features tie.
    saved = joblib.load(PROJECT_ROOT / "models" / f"best_sentiment_{source}.joblib")[0]
    vectorizer = make_tfidf().set_params(vocabulary=dict(saved.vocabulary_)).fit(texts)
    if not np.allclose(vectorizer.idf_, saved.idf_, atol=1e-12, rtol=0):
        raise ValueError(f"Training split changed for {source}. Run notebook 03 first.")
    return vectorizer


def run(tfidf_only=False):
    frames = {}
    texts = []
    slices = {}
    for domain in DOMAINS:
        for split in ('train', 'val', 'test'):
            key = domain, split
            frame = pd.read_csv(DATA_PROCESSED / f'{domain}_{split}.csv', keep_default_na=False)
            frames[key] = frame
            slices[key] = slice(len(texts), len(texts) + len(frame))
            texts.extend(frame.review_text.tolist())
    vectors = None if tfidf_only else encode(texts)
    rows = []
    for source in DOMAINS:
        train = frames[source, 'train']
        tfidf = shared_tfidf(source, train.review_text)
        for method in (('TF-IDF',) if tfidf_only else ('TF-IDF', 'MiniLM')):
            def features(domain, split):
                if method == 'MiniLM':
                    return vectors[slices[domain, split]]
                return tfidf.transform(frames[domain, split].review_text)
            x_train = features(source, 'train')
            x_val = features(source, 'val')
            candidates = []
            for c in (0.1, 1, 10):
                model = LogisticRegression(C=c, max_iter=2000, random_state=42)
                model.fit(x_train, train.sentiment)
                val = scores(frames[source, 'val'].sentiment, model.predict(x_val))
                candidates.append((val['macro_f1'], model))
            best_score, best = max(candidates, key=lambda item: item[0])
            if method == 'MiniLM':
                joblib.dump(best, PROJECT_ROOT / 'models' / f'minilm_lr_{source}.joblib')
            for target in DOMAINS:
                test = frames[target, 'test']
                metrics = scores(test.sentiment, best.predict(features(target, 'test')))
                rows.append(dict(source=source, target=target, representation=method,
                                 C=best.C, val_macro_f1=best_score, n=len(test), **metrics))
    output = PROJECT_ROOT / 'results' / 'advanced.csv'
    output.parent.mkdir(exist_ok=True)
    if tfidf_only:
        previous = pd.read_csv(output)
        mini = previous[previous.representation == "MiniLM"]
        if len(mini) != 4 or set(zip(mini.source, mini.target)) != {(s,t) for s in DOMAINS for t in DOMAINS}:
            raise ValueError("Missing MiniLM results. Run the full experiment.")
        rows.extend(mini.to_dict("records"))
    frame = pd.DataFrame(rows)
    reference = pd.read_csv(output.parent / "classification_test_results.csv")
    for domain in DOMAINS:
        expected = reference[(reference.Dataset == domain.title()) & (reference.Model == "Logistic Regression")]
        actual = frame[(frame.source == domain) & (frame.target == domain) & (frame.representation == "TF-IDF")]
        np.testing.assert_allclose(actual[["accuracy","precision","recall","macro_f1"]].values,
                                   expected[["Accuracy","Precision_Macro","Recall_Macro","Macro_F1"]].values,
                                   rtol=0, atol=1e-6, err_msg=f"Notebook 03 mismatch for {domain}")
    frame.to_csv(output, index=False, float_format='%.6f')
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--tfidf-only", action="store_true")
    run(parser.parse_args().tfidf_only)
