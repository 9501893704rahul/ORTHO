#!/usr/bin/env python3
"""
COAT Framework - Main Example Script

This script demonstrates the complete COAT framework for cross-domain
fake review detection.

Usage:
    python main.py                    # Run with sample data
    python main.py --source hotel --target restaurant
    python main.py --help             # Show all options
"""

import argparse
import sys
import warnings
warnings.filterwarnings('ignore')

from coat import COAT
from utils.data_loader import create_sample_data, load_dataset, DatasetInfo


def parse_args():
    parser = argparse.ArgumentParser(
        description='COAT: Cross-Domain Fake Review Detection via Orthogonal Counterfactual Representations'
    )
    
    # Data arguments
    parser.add_argument('--source', type=str, default='hotel',
                        choices=['hotel', 'restaurant', 'product', 'doctor'],
                        help='Source domain (default: hotel)')
    parser.add_argument('--target', type=str, default='restaurant',
                        choices=['hotel', 'restaurant', 'product', 'doctor'],
                        help='Target domain (default: restaurant)')
    parser.add_argument('--n_samples', type=int, default=200,
                        help='Number of samples per domain (default: 200)')
    
    # Model arguments
    parser.add_argument('--heuristic_threshold', type=float, default=0.3,
                        help='Threshold for heuristic masking (default: 0.3)')
    parser.add_argument('--contextual_percentile', type=float, default=50.0,
                        help='Percentile for contextual masking (default: 50.0)')
    parser.add_argument('--bert_model', type=str, default='bert-base-uncased',
                        help='BERT model for mask infilling (default: bert-base-uncased)')
    parser.add_argument('--top_k', type=int, default=10,
                        help='Top-k predictions per mask (default: 10)')
    parser.add_argument('--lstm_hidden', type=int, default=32,
                        help='LSTM hidden dimension (default: 32)')
    parser.add_argument('--dropout', type=float, default=0.3,
                        help='Dropout rate (default: 0.3)')
    parser.add_argument('--learning_rate', type=float, default=0.001,
                        help='Learning rate (default: 0.001)')
    
    # Training arguments
    parser.add_argument('--bert_epochs', type=int, default=1,
                        help='BERT fine-tuning epochs (default: 1)')
    parser.add_argument('--classifier_epochs', type=int, default=100,
                        help='Classifier training epochs (default: 100)')
    parser.add_argument('--batch_size', type=int, default=32,
                        help='Batch size (default: 32)')
    
    # Other arguments
    parser.add_argument('--seed', type=int, default=42,
                        help='Random seed (default: 42)')
    parser.add_argument('--device', type=str, default=None,
                        help='Device (cuda/cpu, default: auto)')
    parser.add_argument('--save_model', type=str, default=None,
                        help='Path to save trained model')
    
    return parser.parse_args()


def main():
    args = parse_args()
    
    print("=" * 70)
    print("COAT: Cross-Domain Fake Review Detection")
    print("via Orthogonal Counterfactual Representations")
    print("=" * 70)
    print(f"\nSource Domain: {args.source}")
    print(f"Target Domain: {args.target}")
    print(f"Samples per domain: {args.n_samples}")
    
    # Load/create datasets
    print("\n" + "-" * 50)
    print("Loading datasets...")
    print("-" * 50)
    
    source_data = create_sample_data(args.source, n_samples=args.n_samples, seed=args.seed)
    target_data = create_sample_data(args.target, n_samples=args.n_samples, seed=args.seed + 1)
    
    print(f"\nSource ({args.source}): {source_data.get_stats()}")
    print(f"Target ({args.target}): {target_data.get_stats()}")
    
    # Initialize COAT
    print("\n" + "-" * 50)
    print("Initializing COAT framework...")
    print("-" * 50)
    
    coat = COAT(
        heuristic_threshold=args.heuristic_threshold,
        contextual_threshold_percentile=args.contextual_percentile,
        bert_model=args.bert_model,
        top_k_predictions=args.top_k,
        lstm_hidden_dim=args.lstm_hidden,
        lstm_dropout=args.dropout,
        learning_rate=args.learning_rate,
        device=args.device
    )
    
    # Train COAT
    coat.fit(
        source_reviews=source_data.reviews,
        source_labels=source_data.labels,
        target_reviews=target_data.reviews,
        target_labels=target_data.labels,
        source_domain=args.source,
        target_domain=args.target,
        bert_epochs=args.bert_epochs,
        classifier_epochs=args.classifier_epochs,
        batch_size=args.batch_size
    )
    
    # Evaluate
    print("\n" + "-" * 50)
    print("Evaluating on target domain...")
    print("-" * 50)
    
    metrics = coat.evaluate()
    
    # Print detailed report
    print("\nDetailed Classification Report:")
    print(coat.get_classification_report())
    
    # Domain similarity analysis
    print("\n" + "-" * 50)
    print("Domain Similarity Analysis")
    print("-" * 50)
    similarities = coat.get_domain_similarity()
    
    # Show sample counterfactuals
    print("\n" + "-" * 50)
    print("Sample Counterfactuals")
    print("-" * 50)
    samples = coat.get_sample_counterfactuals(n_samples=3)
    
    for i, sample in enumerate(samples, 1):
        print(f"\n--- Sample {i} ({sample['label']}) ---")
        print(f"Original:      {sample['original'][:80]}...")
        print(f"Masked:        {sample['masked'][:80]}...")
        print(f"Counterfactual: {sample['counterfactual'][:80]}...")
    
    # Save model if requested
    if args.save_model:
        coat.save(args.save_model)
    
    print("\n" + "=" * 70)
    print("COAT Experiment Complete!")
    print("=" * 70)
    print(f"\nFinal Results ({args.source} → {args.target}):")
    print(f"  Accuracy:  {metrics['accuracy']:.4f}")
    print(f"  F1-Score:  {metrics['f1_score']:.4f}")
    print(f"  Precision: {metrics['precision']:.4f}")
    print(f"  Recall:    {metrics['recall']:.4f}")
    
    return metrics


if __name__ == '__main__':
    main()
