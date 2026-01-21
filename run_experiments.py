#!/usr/bin/env python3
"""
COAT Framework - Run All Cross-Domain Experiments

This script runs experiments on all source-target domain pairs,
similar to the experiments in the paper.

Usage:
    python run_experiments.py
    python run_experiments.py --n_samples 100 --quick
"""

import argparse
import warnings
import json
from datetime import datetime
from itertools import permutations

warnings.filterwarnings('ignore')

from coat import COAT
from coat.coat_framework import run_cross_domain_experiment
from utils.data_loader import create_sample_data


def parse_args():
    parser = argparse.ArgumentParser(
        description='Run all cross-domain experiments for COAT'
    )
    parser.add_argument('--n_samples', type=int, default=200,
                        help='Samples per domain (default: 200)')
    parser.add_argument('--quick', action='store_true',
                        help='Quick mode with reduced epochs')
    parser.add_argument('--domains', nargs='+', 
                        default=['hotel', 'restaurant', 'product', 'doctor'],
                        help='Domains to include')
    parser.add_argument('--output', type=str, default='experiment_results.json',
                        help='Output file for results')
    parser.add_argument('--seed', type=int, default=42,
                        help='Random seed')
    return parser.parse_args()


def main():
    args = parse_args()
    
    print("=" * 70)
    print("COAT Framework - Cross-Domain Experiments")
    print("=" * 70)
    print(f"\nDomains: {args.domains}")
    print(f"Samples per domain: {args.n_samples}")
    print(f"Quick mode: {args.quick}")
    
    # Training parameters
    if args.quick:
        bert_epochs = 1
        classifier_epochs = 50
    else:
        bert_epochs = 1
        classifier_epochs = 100
    
    # Load all datasets
    print("\n" + "-" * 50)
    print("Loading datasets...")
    print("-" * 50)
    
    datasets = {}
    for i, domain in enumerate(args.domains):
        datasets[domain] = create_sample_data(
            domain, 
            n_samples=args.n_samples, 
            seed=args.seed + i
        )
        stats = datasets[domain].get_stats()
        print(f"  {domain}: {stats['total']} reviews ({stats['fake']} fake, {stats['real']} real)")
    
    # Run all source-target combinations
    print("\n" + "=" * 70)
    print("Running Cross-Domain Experiments")
    print("=" * 70)
    
    all_results = []
    domain_pairs = list(permutations(args.domains, 2))
    
    for i, (source, target) in enumerate(domain_pairs, 1):
        print(f"\n{'#' * 70}")
        print(f"# Experiment {i}/{len(domain_pairs)}: {source} → {target}")
        print(f"{'#' * 70}")
        
        source_data = datasets[source]
        target_data = datasets[target]
        
        # Initialize and train COAT
        coat = COAT(
            heuristic_threshold=0.3,
            contextual_threshold_percentile=50.0,
            lstm_hidden_dim=32,
            lstm_dropout=0.3,
            learning_rate=0.001
        )
        
        coat.fit(
            source_reviews=source_data.reviews,
            source_labels=source_data.labels,
            target_reviews=target_data.reviews,
            target_labels=target_data.labels,
            source_domain=source,
            target_domain=target,
            bert_epochs=bert_epochs,
            classifier_epochs=classifier_epochs
        )
        
        # Evaluate
        metrics = coat.evaluate()
        similarities = coat.get_domain_similarity()
        
        result = {
            'source_domain': source,
            'target_domain': target,
            'metrics': metrics,
            'similarities': similarities
        }
        all_results.append(result)
    
    # Summary
    print("\n" + "=" * 70)
    print("EXPERIMENT SUMMARY")
    print("=" * 70)
    
    print("\n{:<25} {:>12} {:>12} {:>12}".format(
        "Domain Pair", "Accuracy", "F1-Score", "Precision"
    ))
    print("-" * 65)
    
    total_acc = 0
    total_f1 = 0
    
    for result in all_results:
        pair = f"{result['source_domain']} → {result['target_domain']}"
        acc = result['metrics']['accuracy']
        f1 = result['metrics']['f1_score']
        prec = result['metrics']['precision']
        
        print(f"{pair:<25} {acc:>12.4f} {f1:>12.4f} {prec:>12.4f}")
        
        total_acc += acc
        total_f1 += f1
    
    n_experiments = len(all_results)
    print("-" * 65)
    print(f"{'AVERAGE':<25} {total_acc/n_experiments:>12.4f} {total_f1/n_experiments:>12.4f}")
    
    # Save results
    output_data = {
        'timestamp': datetime.now().isoformat(),
        'config': {
            'n_samples': args.n_samples,
            'domains': args.domains,
            'bert_epochs': bert_epochs,
            'classifier_epochs': classifier_epochs
        },
        'results': all_results,
        'summary': {
            'average_accuracy': total_acc / n_experiments,
            'average_f1': total_f1 / n_experiments,
            'n_experiments': n_experiments
        }
    }
    
    with open(args.output, 'w') as f:
        json.dump(output_data, f, indent=2)
    
    print(f"\nResults saved to {args.output}")
    
    return all_results


if __name__ == '__main__':
    main()
