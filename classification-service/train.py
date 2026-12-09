"""Addestramento offline del classificatore dei ticket, con confronto tra modelli.

Uso (dentro Docker, dalla root del progetto):
    docker compose run --rm classification-service python train.py --data data/Dataset.csv --text-col testo --label-col categoria

Procedura:
    1. pulizia del dataset e split stratificato training/test;
    2. model selection con cross-validation stratificata ripetuta sul solo training set,
       confrontando tre famiglie di classificatori su TF-IDF (Naive Bayes, Logistic Regression,
       Linear SVM calibrata), ciascuna con e senza n-grammi di caratteri;
    3. scelta della famiglia indicata con --model (default Logistic Regression) e, al suo interno,
       della configurazione migliore; valutazione sul test set mai visto;
    4. analisi della soglia di confidenza su predizioni out-of-fold dell'intero dataset;
    5. riaddestramento sull'intero dataset e salvataggio.

Opzioni utili:
    --text-col / --label-col   nomi delle colonne del CSV (default: text / category)
    --test-size                quota del dataset usata per la valutazione (default 0.2)
    --cv-repeats               ripetizioni della 5-fold cross-validation (default 3)
    --model                    famiglia del modello finale: logistic_regression (default), svm,
                               naive_bayes, oppure auto (la migliore per F1 macro in cross-validation).
                               Il default e' la Logistic Regression: a parita' di F1 con la SVM, nei test
                               su ticket scritti a mano non manda in "Altro" richieste pertinenti e
                               intercetta piu' richieste fuori tema (vedi README).
    --n-jobs                   processi paralleli (default 1, circa 7 minuti; -1 usa tutti i core ed e'
                               molto piu' veloce, ma in Docker puo' stampare errori "ResourceTracker" innocui)

Output:
    model/model.joblib         pipeline addestrata (caricata dal servizio all'avvio)
    model/metrics.json         confronto tra modelli, metriche sul test set, tabella delle soglie
"""
import argparse
import json
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import (GridSearchCV, RepeatedStratifiedKFold, StratifiedKFold,
                                     cross_val_predict, train_test_split)
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC

from app.pipeline import build_pipeline, char_vectorizer

# Avviso innocuo di scipy recente con scikit-learn 1.5 (opzione "iprint" del solver lbfgs).
warnings.filterwarnings("ignore", message="Unknown solver options")

pd.set_option("display.width", 200)
pd.set_option("display.max_columns", None)

FAMILY_NAMES = {
    "MultinomialNB": "Naive Bayes (multinomiale)",
    "LogisticRegression": "Logistic Regression",
    "CalibratedClassifierCV": "Linear SVM (calibrata)",
}
# Valori di --model -> classe del classificatore nella grid search.
MODEL_CHOICES = {
    "logistic_regression": "LogisticRegression",
    "svm": "CalibratedClassifierCV",
    "naive_bayes": "MultinomialNB",
    "auto": None,
}


def load_dataset(path: str, text_col: str, label_col: str) -> pd.DataFrame:
    # Separatore rilevato automaticamente; codifica UTF-8 o, in alternativa, cp1252 (CSV salvati da Excel).
    try:
        df = pd.read_csv(path, sep=None, engine="python", encoding="utf-8-sig")
    except UnicodeDecodeError:
        df = pd.read_csv(path, sep=None, engine="python", encoding="cp1252")
    missing = [c for c in (text_col, label_col) if c not in df.columns]
    if missing:
        raise SystemExit(
            f"Colonne {missing} non trovate nel CSV. Colonne disponibili: {list(df.columns)}.\n"
            "Usa --text-col e --label-col per indicare quelle corrette."
        )
    df = df[[text_col, label_col]].dropna()
    df[text_col] = df[text_col].astype(str).str.strip()
    df[label_col] = df[label_col].astype(str).str.strip()
    df = df[df[text_col].str.len() > 0].drop_duplicates(subset=[text_col])
    return df


def candidate_grid() -> list[dict]:
    """Spazio di ricerca: tre famiglie di classificatori, ognuna con e senza n-grammi di caratteri.
    Tutti i classificatori forniscono predict_proba, necessario per la soglia di confidenza."""
    features = {
        "features__char": ["drop", char_vectorizer()],
        "features__word__ngram_range": [(1, 1), (1, 2)],
    }
    return [
        {"clf": [MultinomialNB()], "clf__alpha": [0.05, 0.1, 0.5, 1.0], **features},
        {"clf": [LogisticRegression(max_iter=3000, class_weight="balanced")],
         "clf__C": [1.0, 5.0, 10.0, 20.0], **features},
        # LinearSVC non fornisce probabilita': la calibrazione (sigmoid, CV interna) le stima.
        {"clf": [CalibratedClassifierCV(LinearSVC(class_weight="balanced"), cv=5)],
         "clf__estimator__C": [0.1, 0.5, 1.0, 5.0], **features},
    ]


def select_best(cv_results, family: str | None = None) -> int:
    """Criterio di scelta, eventualmente ristretto a una famiglia di modelli: F1 macro media piu'
    alta; a parita', log-loss piu' bassa (probabilita' piu' affidabili per la soglia di confidenza)."""
    f1 = np.asarray(cv_results["mean_test_f1_macro"], dtype=float)
    log_loss = -np.asarray(cv_results["mean_test_neg_log_loss"], dtype=float)
    if family is not None:
        f1 = np.where([type(p["clf"]).__name__ == family for p in cv_results["params"]], f1, -np.inf)
    tied = np.flatnonzero(np.isclose(f1, f1.max(), rtol=0, atol=1e-9))
    return int(tied[np.argmin(log_loss[tied])])


def describe(params: dict) -> dict:
    """Riassunto leggibile (e serializzabile in JSON) di una configurazione della grid search."""
    family = FAMILY_NAMES[type(params["clf"]).__name__]
    hyper = {k.split("__", 1)[1]: v for k, v in params.items() if k.startswith("clf__")}
    return {
        "model": family,
        "hyperparams": {k.replace("estimator__", ""): v for k, v in hyper.items()},
        "word_ngram_range": list(params["features__word__ngram_range"]),
        "char_ngrams": params["features__char"] != "drop",
    }


def comparison_table(cv_results) -> list[dict]:
    """Per ogni famiglia di modello, con e senza n-grammi di caratteri, la configurazione migliore."""
    rows = {}
    for i, params in enumerate(cv_results["params"]):
        d = describe(params)
        key = (d["model"], d["char_ngrams"])
        row = {
            **d,
            "f1_macro_mean": float(cv_results["mean_test_f1_macro"][i]),
            "f1_macro_std": float(cv_results["std_test_f1_macro"][i]),
            "log_loss": float(-cv_results["mean_test_neg_log_loss"][i]),
        }
        best = rows.get(key)
        if best is None or (row["f1_macro_mean"], -row["log_loss"]) > (best["f1_macro_mean"], -best["log_loss"]):
            rows[key] = row
    return sorted(rows.values(), key=lambda r: (-r["f1_macro_mean"], r["log_loss"]))


def main():
    parser = argparse.ArgumentParser(description="Addestra il classificatore SmartDesk")
    parser.add_argument("--data", default="data/dataset.csv")
    parser.add_argument("--text-col", default="text")
    parser.add_argument("--label-col", default="category")
    parser.add_argument("--out", default="model")
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--cv-repeats", type=int, default=3)
    parser.add_argument("--n-jobs", type=int, default=1)
    parser.add_argument("--model", choices=list(MODEL_CHOICES), default="logistic_regression")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    df = load_dataset(args.data, args.text_col, args.label_col)
    X, y = df[args.text_col].tolist(), df[args.label_col].tolist()

    print(f"Dataset: {len(df)} esempi")
    print(df[args.label_col].value_counts().to_string(), "\n")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=args.test_size, stratify=y, random_state=args.seed
    )

    # 1) Model selection: cross-validation stratificata ripetuta sul solo training set.
    grid = GridSearchCV(
        build_pipeline(),
        param_grid=candidate_grid(),
        scoring={"f1_macro": "f1_macro", "neg_log_loss": "neg_log_loss"},
        refit=lambda cv_results: select_best(cv_results, MODEL_CHOICES[args.model]),
        cv=RepeatedStratifiedKFold(n_splits=5, n_repeats=args.cv_repeats, random_state=args.seed),
        n_jobs=args.n_jobs,
    )
    grid.fit(X_train, y_train)

    table = comparison_table(grid.cv_results_)
    print(f"Confronto tra modelli (5-fold CV ripetuta {args.cv_repeats} volte, migliore configurazione per riga):")
    print(f"  {'modello':28s} {'feature':18s} {'F1 macro':>16s} {'log-loss':>9s}  iperparametri")
    for r in table:
        feats = "parole+caratteri" if r["char_ngrams"] else "parole"
        hp = ", ".join(f"{k}={v}" for k, v in r["hyperparams"].items())
        print(f"  {r['model']:28s} {feats:18s} {r['f1_macro_mean']:.3f} ± {r['f1_macro_std']:.3f}   "
              f"{r['log_loss']:.3f}    {hp}, word ngram {tuple(r['word_ngram_range'])}")

    best = describe(grid.cv_results_["params"][grid.best_index_])
    i = grid.best_index_
    best_cv = {
        "f1_macro_mean": float(grid.cv_results_["mean_test_f1_macro"][i]),
        "f1_macro_std": float(grid.cv_results_["std_test_f1_macro"][i]),
        "log_loss": float(-grid.cv_results_["mean_test_neg_log_loss"][i]),
    }
    print(f"\nModello scelto (--model {args.model}): {best['model']} {best['hyperparams']}, "
          f"word ngram {tuple(best['word_ngram_range'])}, n-grammi di caratteri: {best['char_ngrams']} "
          f"(F1 macro CV = {best_cv['f1_macro_mean']:.3f} ± {best_cv['f1_macro_std']:.3f})\n")

    # 2) Valutazione sul test set mai visto durante la selezione.
    y_pred = grid.best_estimator_.predict(X_test)
    labels = sorted(set(y))
    print(classification_report(y_test, y_pred, digits=3))
    print("Matrice di confusione (righe = vero, colonne = predetto):")
    print(pd.DataFrame(confusion_matrix(y_test, y_pred, labels=labels), index=labels, columns=labels), "\n")

    # 3) Analisi della soglia di confidenza su predizioni out-of-fold dell'intero dataset:
    #    ogni ticket e' predetto da un modello che non l'ha visto in addestramento, e la stima
    #    si basa su tutti gli esempi invece che sul solo test set.
    proba = cross_val_predict(
        clone(grid.best_estimator_), X, y,
        cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=args.seed),
        method="predict_proba", n_jobs=args.n_jobs,
    )
    classes = np.array(sorted(set(y)))
    oof_pred, oof_conf, y_arr = classes[proba.argmax(axis=1)], proba.max(axis=1), np.array(y)
    print(f"Soglia di confidenza (predizioni out-of-fold su {len(y)} ticket)")
    print("Soglia | % fallback | accuratezza sui ticket accettati")
    threshold_table = []
    for t in (0.3, 0.4, 0.5, 0.6, 0.7, 0.8):
        mask = oof_conf >= t
        acc = float(np.mean(oof_pred[mask] == y_arr[mask])) if mask.any() else 0.0
        threshold_table.append({"threshold": t, "fallback_rate": float(1 - mask.mean()), "accepted_accuracy": acc})
        print(f"  {t:.1f}  |   {100 * (1 - mask.mean()):5.1f}%   | {acc:.3f}")

    # 4) Modello finale riaddestrato su tutto il dataset con la configurazione scelta.
    final_model = clone(grid.best_estimator_).fit(X, y)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    joblib.dump(final_model, out / "model.joblib")
    (out / "metrics.json").write_text(json.dumps({
        "n_samples": len(df),
        "classes": [str(c) for c in final_model.classes_],
        "selected": {**best, "selection": args.model},
        "cv": {"scheme": f"RepeatedStratifiedKFold(5 x {args.cv_repeats}) sul training set", **best_cv},
        "model_comparison": table,
        "test_accuracy": accuracy_score(y_test, y_pred),
        "test_f1_macro": f1_score(y_test, y_pred, average="macro"),
        "thresholds_source": "predizioni out-of-fold (5-fold CV) sull'intero dataset",
        "thresholds": threshold_table,
    }, indent=2, ensure_ascii=False))
    print(f"\nModello salvato in {out / 'model.joblib'} — classi: {[str(c) for c in final_model.classes_]}")


if __name__ == "__main__":
    main()
