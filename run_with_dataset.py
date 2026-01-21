#!/usr/bin/env python3
"""
COAT Framework - Run Experiments with Real Datasets

This script runs cross-domain fake review detection experiments using:
1. Deceptive Opinion Spam Corpus (Hotel reviews) - Real dataset
2. Synthetic Restaurant, Product, Doctor reviews for cross-domain testing

Usage:
    python run_with_dataset.py
    python run_with_dataset.py --n_samples 100 --quick
"""

import os
import sys
import warnings
import json
import numpy as np
from datetime import datetime
from itertools import permutations

warnings.filterwarnings('ignore')

# Add project to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from coat import COAT
from utils.data_loader import DatasetInfo, create_sample_data


def load_deceptive_opinion_spam_corpus(data_dir: str = "./data/op_spam_v1.4") -> DatasetInfo:
    """
    Load the Deceptive Opinion Spam Corpus (Hotel Reviews).
    
    This dataset contains 1600 hotel reviews:
    - 800 truthful reviews from TripAdvisor
    - 800 deceptive reviews from Amazon Mechanical Turk
    """
    reviews = []
    labels = []
    
    for polarity in ["positive_polarity", "negative_polarity"]:
        polarity_dir = os.path.join(data_dir, polarity)
        if not os.path.exists(polarity_dir):
            continue
            
        for truthfulness in ["truthful_from_TripAdvisor", "deceptive_from_MTurk"]:
            truth_dir = os.path.join(polarity_dir, truthfulness)
            if not os.path.exists(truth_dir):
                continue
                
            label = 1 if "deceptive" in truthfulness else 0  # 1=Fake, 0=Real
            
            for fold in os.listdir(truth_dir):
                fold_dir = os.path.join(truth_dir, fold)
                if not os.path.isdir(fold_dir):
                    continue
                    
                for filename in os.listdir(fold_dir):
                    if filename.endswith('.txt'):
                        filepath = os.path.join(fold_dir, filename)
                        try:
                            with open(filepath, 'r', encoding='utf-8', errors='ignore') as f:
                                review = f.read().strip()
                                if review:
                                    reviews.append(review)
                                    labels.append(label)
                        except Exception as e:
                            print(f"Error reading {filepath}: {e}")
    
    print(f"Loaded {len(reviews)} hotel reviews from Deceptive Opinion Spam Corpus")
    print(f"  - Real reviews: {labels.count(0)}")
    print(f"  - Fake reviews: {labels.count(1)}")
    
    return DatasetInfo(
        reviews=reviews,
        labels=labels,
        domain="hotel",
        source="Deceptive Opinion Spam Corpus (Ott et al.)"
    )


def run_experiment(source_data: DatasetInfo, 
                   target_data: DatasetInfo,
                   source_name: str,
                   target_name: str,
                   n_samples: int = None,
                   bert_epochs: int = 1,
                   classifier_epochs: int = 100,
                   seed: int = 42) -> dict:
    """Run a single cross-domain experiment."""
    
    print(f"\n{'='*70}")
    print(f"EXPERIMENT: {source_name} → {target_name}")
    print(f"{'='*70}")
    
    # Sample if needed
    np.random.seed(seed)
    
    if n_samples and len(source_data.reviews) > n_samples:
        indices = np.random.choice(len(source_data.reviews), n_samples, replace=False)
        source_reviews = [source_data.reviews[i] for i in indices]
        source_labels = [source_data.labels[i] for i in indices]
    else:
        source_reviews = source_data.reviews
        source_labels = source_data.labels
        
    if n_samples and len(target_data.reviews) > n_samples:
        indices = np.random.choice(len(target_data.reviews), n_samples, replace=False)
        target_reviews = [target_data.reviews[i] for i in indices]
        target_labels = [target_data.labels[i] for i in indices]
    else:
        target_reviews = target_data.reviews
        target_labels = target_data.labels
    
    print(f"Source ({source_name}): {len(source_reviews)} reviews")
    print(f"Target ({target_name}): {len(target_reviews)} reviews")
    
    # Initialize COAT
    coat = COAT(
        heuristic_threshold=0.3,
        contextual_threshold_percentile=50.0,
        lstm_hidden_dim=32,
        lstm_dropout=0.3,
        learning_rate=0.001
    )
    
    # Train
    coat.fit(
        source_reviews=source_reviews,
        source_labels=source_labels,
        target_reviews=target_reviews,
        target_labels=target_labels,
        source_domain=source_name,
        target_domain=target_name,
        bert_epochs=bert_epochs,
        classifier_epochs=classifier_epochs,
        show_progress=True
    )
    
    # Evaluate
    metrics = coat.evaluate()
    
    # Get domain similarity
    similarities = coat.get_domain_similarity()
    
    # Get classification report
    report = coat.get_classification_report()
    print("\nClassification Report:")
    print(report)
    
    return {
        'source_domain': source_name,
        'target_domain': target_name,
        'source_samples': len(source_reviews),
        'target_samples': len(target_reviews),
        'metrics': metrics,
        'similarities': similarities
    }


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--n_samples', type=int, default=200, 
                        help='Samples per domain (default: 200)')
    parser.add_argument('--quick', action='store_true',
                        help='Quick mode with fewer epochs')
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()
    
    # Training parameters
    if args.quick:
        bert_epochs = 1
        classifier_epochs = 50
    else:
        bert_epochs = 1
        classifier_epochs = 100
    
    print("="*70)
    print("COAT Framework - Cross-Domain Fake Review Detection")
    print("Experiments with Real and Synthetic Datasets")
    print("="*70)
    print(f"\nConfiguration:")
    print(f"  - Samples per domain: {args.n_samples}")
    print(f"  - BERT epochs: {bert_epochs}")
    print(f"  - Classifier epochs: {classifier_epochs}")
    print(f"  - Random seed: {args.seed}")
    
    # Load datasets
    print("\n" + "-"*50)
    print("Loading Datasets...")
    print("-"*50)
    
    # Load real hotel dataset
    hotel_data = load_deceptive_opinion_spam_corpus()
    
    # Create synthetic datasets for other domains
    restaurant_data = create_sample_data('restaurant', n_samples=args.n_samples*2, seed=args.seed+1)
    product_data = create_sample_data('product', n_samples=args.n_samples*2, seed=args.seed+2)
    doctor_data = create_sample_data('doctor', n_samples=args.n_samples*2, seed=args.seed+3)
    
    datasets = {
        'hotel': hotel_data,
        'restaurant': restaurant_data,
        'product': product_data,
        'doctor': doctor_data
    }
    
    print("\nDataset Summary:")
    for name, data in datasets.items():
        stats = data.get_stats()
        print(f"  {name}: {stats['total']} reviews ({stats['fake']} fake, {stats['real']} real)")
    
    # Define experiment pairs
    # Using hotel (real data) as source, and others as targets
    experiment_pairs = [
        ('hotel', 'restaurant'),
        ('hotel', 'product'),
        ('hotel', 'doctor'),
        ('restaurant', 'hotel'),
        ('product', 'hotel'),
        ('doctor', 'hotel'),
    ]
    
    # Run experiments
    all_results = []
    
    for source_name, target_name in experiment_pairs:
        result = run_experiment(
            source_data=datasets[source_name],
            target_data=datasets[target_name],
            source_name=source_name,
            target_name=target_name,
            n_samples=args.n_samples,
            bert_epochs=bert_epochs,
            classifier_epochs=classifier_epochs,
            seed=args.seed
        )
        all_results.append(result)
    
    # Print Summary
    print("\n" + "="*70)
    print("EXPERIMENT SUMMARY")
    print("="*70)
    
    print("\n{:<25} {:>12} {:>12} {:>12} {:>12}".format(
        "Domain Pair", "Accuracy", "F1-Score", "Precision", "Recall"
    ))
    print("-"*70)
    
    total_acc = 0
    total_f1 = 0
    
    for result in all_results:
        pair = f"{result['source_domain']} → {result['target_domain']}"
        acc = result['metrics']['accuracy']
        f1 = result['metrics']['f1_score']
        prec = result['metrics']['precision']
        rec = result['metrics']['recall']
        
        print(f"{pair:<25} {acc:>12.4f} {f1:>12.4f} {prec:>12.4f} {rec:>12.4f}")
        
        total_acc += acc
        total_f1 += f1
    
    n_experiments = len(all_results)
    print("-"*70)
    print(f"{'AVERAGE':<25} {total_acc/n_experiments:>12.4f} {total_f1/n_experiments:>12.4f}")
    
    # Domain Similarity Analysis
    print("\n" + "="*70)
    print("DOMAIN SIMILARITY ANALYSIS")
    print("="*70)
    
    print("\n{:<25} {:>15} {:>18} {:>18}".format(
        "Domain Pair", "Src↔Tgt", "Src↔Counterfact", "Counterfact↔Tgt"
    ))
    print("-"*70)
    
    for result in all_results:
        pair = f"{result['source_domain']} → {result['target_domain']}"
        sim = result['similarities']
        print(f"{pair:<25} {sim['source_target']:>15.4f} {sim['source_counterfactual']:>18.4f} {sim['counterfactual_target']:>18.4f}")
    
    # Save results
    output_file = 'experiment_results.json'
    output_data = {
        'timestamp': datetime.now().isoformat(),
        'config': {
            'n_samples': args.n_samples,
            'bert_epochs': bert_epochs,
            'classifier_epochs': classifier_epochs,
            'seed': args.seed
        },
        'results': all_results,
        'summary': {
            'average_accuracy': total_acc / n_experiments,
            'average_f1': total_f1 / n_experiments,
            'n_experiments': n_experiments
        }
    }
    
    with open(output_file, 'w') as f:
        json.dump(output_data, f, indent=2)
    
    print(f"\nResults saved to {output_file}")
    
    # Final Summary
    print("\n" + "="*70)
    print("FINAL RESULTS")
    print("="*70)
    print(f"\nAverage Accuracy: {total_acc/n_experiments:.2%}")
    print(f"Average F1-Score: {total_f1/n_experiments:.2%}")
    print(f"\nTotal experiments: {n_experiments}")
    
    return all_results


if __name__ == '__main__':
    main()
