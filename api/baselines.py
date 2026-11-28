import json
import sys
from functools import lru_cache
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Thread

import joblib
import pandas as pd

from src.data.preprocess import ID2LABEL
from src.features.feature_engineering import build_structural_matrix, combine_tfidf_and_structural


@lru_cache(maxsize=1)
def load_models():
    return joblib.load(Path('models/classical/demo.joblib'))


def predict_sentences(sentences):
    bundle = load_models()
    count = len(sentences)
    frame = pd.DataFrame({
        'text': sentences,
        'line_number': range(count),
        'total_lines': count,
        'relative_position': [index / count for index in range(count)],
        'line_length': [len(sentence) for sentence in sentences],
    })
    linear = bundle['linear_vectorizer'].transform(sentences)
    trees = bundle['tree_vectorizer'].transform(sentences)
    positions, _, _ = build_structural_matrix(frame, mu=bundle['length_mean'], sd=bundle['length_std'])
    features = {
        'logreg_position': combine_tfidf_and_structural(linear, positions),
        'logreg': linear,
        'xgboost': trees,
        'random_forest': trees,
    }

    predictions = {}
    for name, model in bundle['models'].items():
        probabilities = model.predict_proba(features[name])
        predictions[name] = [
            {'label': ID2LABEL[int(model.classes_[top])], 'score': float(scores[top])}
            for scores, top in zip(probabilities, probabilities.argmax(axis=1))
        ]
    return {'predictions': predictions, 'macroF1': bundle['macro_f1']}


def classify(raw_body):
    try:
        payload = json.loads(raw_body)
    except ValueError:
        payload = None
    sentences = payload.get('sentences') if isinstance(payload, dict) else None
    if (not isinstance(sentences, list) or not 1 <= len(sentences) <= 30
            or not all(isinstance(sentence, str) and sentence.strip() for sentence in sentences)
            or len(' '.join(sentences)) > 6000):
        return 400, {'error': 'Enter an abstract up to 6,000 characters and 30 sentences.'}
    try:
        return 200, predict_sentences(sentences)
    except FileNotFoundError:
        return 503, {'error': 'The classical model bundle is unavailable.'}


class handler(BaseHTTPRequestHandler):
    def do_POST(self):
        content_length = self.headers.get('Content-Length', '0')
        length = int(content_length) if content_length.isdecimal() else 0
        status, result = classify(self.rfile.read(length) if 0 < length <= 65536 else b'')
        body = json.dumps(result).encode('utf-8')
        self.send_response(status)
        self.send_header('Content-Type', 'application/json')
        self.send_header('Content-Length', str(len(body)))
        self.end_headers()
        self.wfile.write(body)


if __name__ == '__main__':
    load_models()
    with ThreadingHTTPServer(('127.0.0.1', 0), handler) as server:
        def stop_on_parent_exit():
            sys.stdin.buffer.read(1)
            server.shutdown()

        Thread(target=stop_on_parent_exit, daemon=True).start()
        print(server.server_port, flush=True)
        server.serve_forever()
