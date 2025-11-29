#!/usr/bin/env python3
"""Evaluate intent classification:
- Generates embeddings with the project's embedding model
- Trains a simple classifier (LogisticRegression)
- Produces a learning curve and confusion matrix plot
"""
import argparse
import json
import os
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split, learning_curve
from sklearn.metrics import confusion_matrix, classification_report, accuracy_score
import matplotlib.pyplot as plt
import seaborn as sns

from sentence_transformers import SentenceTransformer


def main(args):
    config_path = Path(args.config)
    if not config_path.exists():
        print(f"Config file not found: {config_path}")
        sys.exit(1)

    # Read config file using UTF-8 to avoid locale decoding errors on Windows
    config = json.loads(config_path.read_text(encoding='utf-8'))
    data_path = Path(config['preprocessing']['processed_data_path'])
    if not data_path.exists():
        print(f"Processed data not found: {data_path}")
        sys.exit(1)

    print(f"Loading data from: {data_path}")
    df = pd.read_csv(data_path)
    if args.sample and args.sample < len(df):
        df = df.sample(n=args.sample, random_state=42).reset_index(drop=True)
        print(f"Sampled {len(df)} rows for quicker eval")

    texts = df['instruction_clean'].astype(str).tolist()
    labels = df['intent'].astype(str).tolist()

    print("Loading embedding model:", config['models']['embedding_model'])
    model = SentenceTransformer(config['models']['embedding_model'])

    print("Encoding texts to embeddings (this may take a while)...")
    embeddings = model.encode(texts, batch_size=64, show_progress_bar=True)
    embeddings = np.array(embeddings)
    print("Embeddings shape:", embeddings.shape)

    le = LabelEncoder()
    y = le.fit_transform(labels)
    X = embeddings

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=args.test_size, random_state=42, stratify=y
    )

    print("Training classifier (LogisticRegression)...")
    clf = LogisticRegression(max_iter=1000, multi_class='auto', solver='lbfgs')
    clf.fit(X_train, y_train)

    y_pred = clf.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    print(f"Test accuracy: {acc:.4f}")

    print("Classification report:")
    print(classification_report(y_test, y_pred, target_names=le.classes_))

    # Confusion matrix
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(12, 10))
    sns.heatmap(cm, annot=False, fmt='d', cmap='Blues')
    plt.title('Confusion Matrix')
    plt.ylabel('True label')
    plt.xlabel('Predicted label')
    out_cm = Path(args.outdir) / 'confusion_matrix.png'
    plt.tight_layout()
    plt.savefig(out_cm)
    plt.close()
    print(f"Saved confusion matrix to {out_cm}")

    # Learning curve
    print("Computing learning curve (may take a while)...")
    train_sizes, train_scores, test_scores = learning_curve(
        clf, X, y, cv=5, train_sizes=np.linspace(0.1, 1.0, 5), scoring='accuracy', n_jobs=1
    )

    train_scores_mean = np.mean(train_scores, axis=1)
    test_scores_mean = np.mean(test_scores, axis=1)

    plt.figure()
    plt.plot(train_sizes, train_scores_mean, 'o-', color='r', label='Training score')
    plt.plot(train_sizes, test_scores_mean, 'o-', color='g', label='Cross-validation score')
    plt.title('Learning Curve')
    plt.xlabel('Training examples')
    plt.ylabel('Score')
    plt.legend(loc='best')
    out_lc = Path(args.outdir) / 'learning_curve.png'
    plt.tight_layout()
    plt.savefig(out_lc)
    plt.close()
    print(f"Saved learning curve to {out_lc}")

    print("Done.")


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default='config.json')
    parser.add_argument('--sample', type=int, default=2000, help='Sample size to speed up eval (default 2000)')
    parser.add_argument('--test-size', type=float, default=0.2)
    parser.add_argument('--outdir', default='eval_outputs')
    args = parser.parse_args()

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    main(args)
