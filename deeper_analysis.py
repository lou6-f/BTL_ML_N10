"""Diagnostics on fixed test sets. Reproduce with python deeper_analysis.py after advanced.py."""
import random
import re
import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.metrics import f1_score
from advanced import shared_tfidf, encode, PROJECT_ROOT, DATA_PROCESSED, DOMAINS

def macro(y, p):
    matrix = np.bincount(3*y+p, minlength=9).reshape(3,3)
    return np.mean(2*matrix.diagonal()/np.maximum(matrix.sum(0)+matrix.sum(1),1))

def paired(y, a, b, size=10000):
    rng = np.random.default_rng(42)
    delta = []
    for _ in range(size):
        i = rng.integers(0,len(y),len(y))
        delta.append(macro(y[i],a[i])-macro(y[i],b[i]))
    return np.quantile(delta,[.025,.975])

def typo(text, rng):
    # Select one eligible word and swap a single pair of different internal letters.
    options = []
    for word in re.finditer(r'\b[A-Za-z]{5,}\b',text):
        pairs = [j for j in range(word.start()+1,word.end()-2) if text[j]!=text[j+1]]
        if pairs:
            options.append(pairs)
    if not options:
        return text
    i = rng.choice(rng.choice(options))
    return text[:i]+text[i+1]+text[i]+text[i+2:]

def run():
    result = PROJECT_ROOT/'results'
    tests = {d:pd.read_csv(DATA_PROCESSED/f'{d}_test.csv',keep_default_na=False) for d in DOMAINS}
    refs = pd.read_csv(result/'classification_test_results.csv')
    transfer, boot, stress, terms, errors = [], [], [], [], []
    for d in DOMAINS:
        tr = pd.read_csv(DATA_PROCESSED/f'{d}_train.csv',keep_default_na=False)
        te = tests[d]
        v = shared_tfidf(d,tr.review_text)
        X = v.transform(tr.review_text)
        lr = LogisticRegression(C=10,max_iter=2000,random_state=42).fit(X,tr.sentiment)
        svm = LinearSVC(C=10 if d=='amazon' else 1,max_iter=5000,random_state=42).fit(X,tr.sentiment)
        Z = v.transform(te.review_text)
        y = te.sentiment.to_numpy()
        a,b = lr.predict(Z),svm.predict(Z)
        for name,p in [('Logistic Regression',a),('Linear SVM',b)]:
            ref = refs[(refs.Dataset==d.title()) & (refs.Model==name)].Macro_F1.item()
            np.testing.assert_allclose(macro(y,p),ref,atol=1e-6)
        lo,hi = paired(y,a,b)
        boot.append([d,macro(y,a),macro(y,b),macro(y,a)-macro(y,b),lo,hi])
        for k in range(3):
            w = lr.coef_[k]
            for i in np.argsort(-w)[:8]:
                terms.append([d,k,v.get_feature_names_out()[i],w[i]])
        for target,t in tests.items():
            tokens = [tok for s in t.review_text for tok in v.build_analyzer()(s) if ' ' not in tok]
            missing = sum(tok not in v.vocabulary_ for tok in tokens)
            z = v.transform(t.review_text)
            transfer.append([d,target,len(tokens),missing,missing/len(tokens),sum(z.getnnz(axis=1)==0),
                             macro(t.sentiment.to_numpy(),lr.predict(z))])
        for k,g in te.groupby('rating'):
            ids = g.index.to_numpy()
            pred = joblib.load(PROJECT_ROOT/'models'/f'best_regressor_{d}.joblib').predict(g.review_text).clip(1,5)
            errors.append([d,k,len(g),np.mean(pred-k),np.mean(abs(pred-k)),np.mean(a[ids]==y[ids])])
        rng=random.Random(42)
        changed = [typo(t,rng) for t in te.review_text]
        original = te.review_text.tolist()
        eligible = np.count_nonzero(te.review_text.to_numpy()!=changed)
        mini = joblib.load(PROJECT_ROOT/'models'/f'minilm_lr_{d}.joblib')
        clean,noisy = np.split(mini.predict(encode(original+changed, batch_size=1)),2)
        for name,p,q in [('TF-IDF',a,lr.predict(v.transform(changed))),('MiniLM',clean,noisy)]:
            stress.append([d,name,eligible,(p!=q).sum(),macro(y,p),macro(y,q),macro(y,q)-macro(y,p)])
    for name,rows,fields in [
        ('paired_bootstrap',boot,'dataset lr svm delta low high'),
        ('vocabulary_coverage',transfer,'source target tokens missing oov_rate zero_vectors macro_f1'),
        ('word_coefficients',terms,'dataset label feature coefficient'),
        ('typo_stress',stress,'dataset model eligible flipped original noisy delta'),
        ('rating_errors',errors,'dataset rating n bias mae lr_recall_for_star_group')]:
        pd.DataFrame(rows,columns=fields.split()).to_csv(result/(name+'.csv'),index=False,float_format='%.8f')

if __name__=='__main__':
    run()
