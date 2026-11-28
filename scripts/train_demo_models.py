from pathlib import Path
from tempfile import TemporaryDirectory

import joblib
from sklearn.base import clone
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split

from src.data.preprocess import LABEL2ID, parse_pubmed_rct
from src.features.feature_engineering import build_structural_matrix, build_tfidf, combine_tfidf_and_structural
from src.models.classical.train_classical import get_classical_models


def main(cache=None):
    data_dir = Path('pubmed-rct/PubMed_20k_RCT')
    output = Path('models/classical/demo.joblib')
    train = parse_pubmed_rct(data_dir / 'train.txt')
    test = parse_pubmed_rct(data_dir / 'test.txt')
    train_labels = train['label'].map(LABEL2ID)
    test_labels = test['label'].map(LABEL2ID)

    def fit(name, estimator, inputs, labels=None):
        if cache is not None and (path := cache / f'{name}.joblib').exists():
            return joblib.load(path)
        print(f'Fitting {name}', flush=True)
        return estimator.fit(inputs, labels)

    linear = fit('tfidf_200k', build_tfidf(max_features=200000), train['text'])
    trees = fit('tfidf_20k', build_tfidf(max_features=20000), train['text'])
    linear_train, linear_test = linear.transform(train['text']), linear.transform(test['text'])
    trees_train, trees_test = trees.transform(train['text']), trees.transform(test['text'])
    structural_train, mean, std = build_structural_matrix(train)
    structural_test, _, _ = build_structural_matrix(test, mu=mean, sd=std)

    estimators = get_classical_models()
    estimators['logreg_position'] = clone(estimators['logreg']).set_params(n_jobs=4)
    # Preserve the training label distribution in the smaller XGBoost sample.
    xgb_rows, _ = train_test_split(range(len(train)), train_size=18000, stratify=train_labels, random_state=42)
    estimators['xgboost'].set_params(n_estimators=40, max_bin=32, n_jobs=4)
    datasets = {
        'xgboost': (trees_train[xgb_rows], trees_test),
        'logreg_position': (combine_tfidf_and_structural(linear_train, structural_train),
                            combine_tfidf_and_structural(linear_test, structural_test)),
        'logreg': (linear_train, linear_test),
        'random_forest': (trees_train, trees_test),
    }
    models, scores = {}, {}
    for name, (inputs, held_out) in datasets.items():
        labels = train_labels.iloc[xgb_rows] if name == 'xgboost' else train_labels
        model = fit(name, estimators[name], inputs, labels)
        model.set_params(n_jobs=1)
        models[name] = model
        scores[name] = float(f1_score(test_labels, model.predict(held_out), average='macro'))
        print(f'{name} held-out macro-F1 {scores[name]:.4f}', flush=True)

    bundle = {
        'models': models,
        'macro_f1': scores,
        'linear_vectorizer': linear,
        'tree_vectorizer': trees,
        'length_mean': mean,
        'length_std': std,
    }
    with TemporaryDirectory(dir=output.parent) as staging_dir:
        staged_model = Path(staging_dir) / output.name
        joblib.dump(bundle, staged_model, compress=3)
        staged_model.replace(output)


if __name__ == '__main__':
    main()
