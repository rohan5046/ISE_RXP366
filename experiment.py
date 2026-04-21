import pandas as pd
import numpy as np
import os
import re

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.metrics import precision_score, recall_score, f1_score

import nltk
nltk.download('stopwords', quiet=True)
from nltk.corpus import stopwords

# Text preprocessing
NLTK_stop_words_list = stopwords.words('english')
custom_stop_words_list = ['...']
final_stop_words_list = NLTK_stop_words_list + custom_stop_words_list

def remove_html(text):
    html = re.compile(r'<.*?>')
    return html.sub(r'', text)

def remove_emoji(text):
    emoji_pattern = re.compile("["
                               u"\U0001F600-\U0001F64F"
                               u"\U0001F300-\U0001F5FF"
                               u"\U0001F680-\U0001F6FF"
                               u"\U0001F1E0-\U0001F1FF"
                               u"\U00002702-\U000027B0"
                               u"\U000024C2-\U0001F251"
                               "]+", flags=re.UNICODE)
    return emoji_pattern.sub(r'', text)

def remove_stopwords(text):
    return " ".join([word for word in str(text).split() if word not in final_stop_words_list])

def clean_str(string):
    string = re.sub(r"[^A-Za-z0-9(),.!?\'\`]", " ", string)
    string = re.sub(r"\'s", " \'s", string)
    string = re.sub(r"\'ve", " \'ve", string)
    string = re.sub(r"\)", " ) ", string)
    string = re.sub(r"\?", " ? ", string)
    string = re.sub(r"\s{2,}", " ", string)
    string = re.sub(r"\\", "", string)
    string = re.sub(r"\'", "", string)
    string = re.sub(r"\"", "", string)
    return string.strip().lower()

TEXT_COLS = ['Title', 'Body', 'Comments']


def run(data, repeat=30, test_size=0.2):
    """Run the proposed LinearSVC method on a dataset.

    Returns per-repeat lists of (precisions, recalls, f1_scores).
    """
    df = data.copy()
    df['text'] = ''
    for col in TEXT_COLS:
        if col in df.columns:
            df['text'] = df['text'] + ' ' + df[col].fillna('')
    df['text'] = df['text'].str.strip()

    for fn in [remove_html, remove_emoji, remove_stopwords, clean_str]:
        df['text'] = df['text'].apply(fn)

    precisions, recalls, f1_scores = [], [], []

    for repeated_time in range(repeat):
        X_train, X_test, y_train, y_test = train_test_split(
            df['text'].values,
            df['class'].values,
            test_size=test_size,
            random_state=42 + repeated_time,
            stratify=df['class'].values
        )

        tfidf = TfidfVectorizer(
            ngram_range=(1, 2),
            max_features=10000,
            use_idf=False,
            sublinear_tf=True
        )
        X_train_tfidf = tfidf.fit_transform(X_train)
        X_test_tfidf = tfidf.transform(X_test)

        grid = GridSearchCV(
            LinearSVC(class_weight='balanced', max_iter=2000),
            {'C': [0.01, 0.1, 1.0, 10.0, 100.0]},
            cv=5, scoring='f1'
        )
        grid.fit(X_train_tfidf, y_train)
        y_pred = grid.best_estimator_.predict(X_test_tfidf)

        precisions.append(precision_score(y_test, y_pred, zero_division=0))
        recalls.append(recall_score(y_test, y_pred, zero_division=0))
        f1_scores.append(f1_score(y_test, y_pred, zero_division=0))

    return precisions, recalls, f1_scores


if __name__ == '__main__':
    projects = ['tensorflow', 'pytorch', 'keras', 'incubator-mxnet', 'caffe']
    REPEAT = 30
    TEST_SIZE = 0.3

    all_summary = []

    for project in projects:
        print(f'\n===== {project} =====')

        path = os.path.join(os.path.dirname(__file__), 'datasets', f'{project}.csv')
        data = pd.read_csv(path)

        precisions, recalls, f1_scores = run(data, repeat=REPEAT, test_size=TEST_SIZE)

        avg_p  = np.mean(precisions)
        avg_r  = np.mean(recalls)
        avg_f1 = np.mean(f1_scores)

        print(f'Proposed  -> Precision: {avg_p:.4f}  Recall: {avg_r:.4f}  F1: {avg_f1:.4f}')

        all_summary.append({
            'project': project,
            'model': 'proposed',
            'precision': avg_p,
            'recall': avg_r,
            'f1': avg_f1,
        })

    out_path = os.path.join(os.path.dirname(__file__), 'results_summary.csv')
    pd.DataFrame(all_summary).to_csv(out_path, index=False)
    print(f'\nResults saved to: {out_path}')
