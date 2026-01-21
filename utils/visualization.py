"""
Visualization Utilities for COAT Framework

Provides functions for:
- Training history plots
- t-SNE embedding visualizations
- Domain similarity analysis
"""

import numpy as np
from typing import List, Dict, Optional, Tuple
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.manifold import TSNE


def plot_training_history(history: Dict[str, List[float]], 
                          save_path: Optional[str] = None,
                          figsize: Tuple = (12, 4)):
    """
    Plot training history (loss and accuracy curves).
    
    Args:
        history: Dictionary with 'train_loss', 'train_acc', 'val_loss', 'val_acc'
        save_path: Path to save figure (optional)
        figsize: Figure size
    """
    fig, axes = plt.subplots(1, 2, figsize=figsize)
    
    # Loss plot
    axes[0].plot(history['train_loss'], label='Train Loss', color='blue')
    axes[0].plot(history['val_loss'], label='Val Loss', color='orange')
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Loss')
    axes[0].set_title('Training and Validation Loss')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    
    # Accuracy plot
    axes[1].plot(history['train_acc'], label='Train Acc', color='blue')
    axes[1].plot(history['val_acc'], label='Val Acc', color='orange')
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('Accuracy')
    axes[1].set_title('Training and Validation Accuracy')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Figure saved to {save_path}")
    
    plt.show()
    return fig


def plot_embeddings_tsne(embeddings_dict: Dict[str, np.ndarray],
                         labels_dict: Optional[Dict[str, np.ndarray]] = None,
                         save_path: Optional[str] = None,
                         figsize: Tuple = (10, 8),
                         perplexity: int = 30,
                         random_state: int = 42):
    """
    Plot t-SNE visualization of embeddings from different domains.
    
    Args:
        embeddings_dict: Dictionary mapping domain names to embedding arrays
        labels_dict: Optional dictionary mapping domain names to label arrays
        save_path: Path to save figure
        figsize: Figure size
        perplexity: t-SNE perplexity parameter
        random_state: Random seed
    """
    # Combine all embeddings
    all_embeddings = []
    domain_labels = []
    class_labels = []
    
    for domain_name, embeddings in embeddings_dict.items():
        all_embeddings.append(embeddings)
        domain_labels.extend([domain_name] * len(embeddings))
        
        if labels_dict and domain_name in labels_dict:
            class_labels.extend(labels_dict[domain_name])
        else:
            class_labels.extend([None] * len(embeddings))
    
    all_embeddings = np.vstack(all_embeddings)
    
    # Apply t-SNE
    print("Computing t-SNE projection...")
    tsne = TSNE(n_components=2, perplexity=perplexity, random_state=random_state)
    embeddings_2d = tsne.fit_transform(all_embeddings)
    
    # Create plot
    fig, ax = plt.subplots(figsize=figsize)
    
    # Color palette for domains
    domains = list(embeddings_dict.keys())
    colors = plt.cm.Set1(np.linspace(0, 1, len(domains)))
    domain_color_map = {d: c for d, c in zip(domains, colors)}
    
    # Plot each domain
    start_idx = 0
    for domain_name, embeddings in embeddings_dict.items():
        end_idx = start_idx + len(embeddings)
        domain_points = embeddings_2d[start_idx:end_idx]
        
        ax.scatter(
            domain_points[:, 0],
            domain_points[:, 1],
            c=[domain_color_map[domain_name]],
            label=domain_name,
            alpha=0.6,
            s=50
        )
        start_idx = end_idx
    
    ax.set_xlabel('t-SNE Dimension 1')
    ax.set_ylabel('t-SNE Dimension 2')
    ax.set_title('t-SNE Visualization of Domain Embeddings')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Figure saved to {save_path}")
    
    plt.show()
    return fig


def plot_domain_similarity(similarities: Dict[str, float],
                           save_path: Optional[str] = None,
                           figsize: Tuple = (8, 6)):
    """
    Plot domain similarity comparison.
    
    Args:
        similarities: Dictionary with similarity scores
        save_path: Path to save figure
        figsize: Figure size
    """
    fig, ax = plt.subplots(figsize=figsize)
    
    labels = list(similarities.keys())
    values = list(similarities.values())
    
    # Create bar plot
    bars = ax.bar(labels, values, color=['#3498db', '#e74c3c', '#2ecc71'])
    
    # Add value labels on bars
    for bar, val in zip(bars, values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.01,
            f'{val:.4f}',
            ha='center',
            va='bottom',
            fontsize=10
        )
    
    ax.set_ylabel('Cosine Similarity')
    ax.set_title('Domain Similarity Analysis')
    ax.set_ylim(0, 1.1)
    ax.grid(True, alpha=0.3, axis='y')
    
    # Rotate x labels for readability
    plt.xticks(rotation=15, ha='right')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Figure saved to {save_path}")
    
    plt.show()
    return fig


def plot_experiment_results(results: List[Dict],
                            metric: str = 'accuracy',
                            save_path: Optional[str] = None,
                            figsize: Tuple = (12, 6)):
    """
    Plot results from multiple cross-domain experiments.
    
    Args:
        results: List of experiment result dictionaries
        metric: Metric to plot ('accuracy', 'f1_score', etc.)
        save_path: Path to save figure
        figsize: Figure size
    """
    fig, ax = plt.subplots(figsize=figsize)
    
    # Extract data
    labels = [f"{r['source_domain']} → {r['target_domain']}" for r in results]
    values = [r['metrics'][metric] for r in results]
    
    # Create bar plot
    x = np.arange(len(labels))
    bars = ax.bar(x, values, color='steelblue', alpha=0.8)
    
    # Add value labels
    for bar, val in zip(bars, values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.01,
            f'{val:.2%}',
            ha='center',
            va='bottom',
            fontsize=9
        )
    
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=45, ha='right')
    ax.set_ylabel(metric.replace('_', ' ').title())
    ax.set_title(f'Cross-Domain Experiment Results ({metric})')
    ax.set_ylim(0, 1.1)
    ax.grid(True, alpha=0.3, axis='y')
    
    # Add average line
    avg = np.mean(values)
    ax.axhline(y=avg, color='red', linestyle='--', label=f'Average: {avg:.2%}')
    ax.legend()
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Figure saved to {save_path}")
    
    plt.show()
    return fig


def plot_confusion_matrix(y_true: List[int],
                          y_pred: List[int],
                          class_names: List[str] = ['Real', 'Fake'],
                          save_path: Optional[str] = None,
                          figsize: Tuple = (8, 6)):
    """
    Plot confusion matrix.
    
    Args:
        y_true: True labels
        y_pred: Predicted labels
        class_names: Names for classes
        save_path: Path to save figure
        figsize: Figure size
    """
    from sklearn.metrics import confusion_matrix
    
    cm = confusion_matrix(y_true, y_pred)
    
    fig, ax = plt.subplots(figsize=figsize)
    
    sns.heatmap(
        cm,
        annot=True,
        fmt='d',
        cmap='Blues',
        xticklabels=class_names,
        yticklabels=class_names,
        ax=ax
    )
    
    ax.set_xlabel('Predicted')
    ax.set_ylabel('True')
    ax.set_title('Confusion Matrix')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Figure saved to {save_path}")
    
    plt.show()
    return fig
