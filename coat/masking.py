"""
Phase I: Two-Step Masking Module

This module implements the two-step masking strategy from the COAT framework:
1. Heuristic Masking - masks words based on domain affinity scores using conditional probability
2. Contextual Masking - masks words based on attention weights from a domain classifier
"""

import numpy as np
from collections import Counter, defaultdict
from typing import List, Tuple, Dict, Set, Optional
import torch
import torch.nn as nn
from transformers import BertTokenizer, BertModel
import nltk
from nltk.corpus import stopwords
from tqdm import tqdm

# Download required NLTK data
try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('stopwords', quiet=True)

try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt', quiet=True)

try:
    nltk.data.find('tokenizers/punkt_tab')
except LookupError:
    nltk.download('punkt_tab', quiet=True)


class HeuristicMasker:
    """
    Step 1: Heuristic Masking
    
    Masks words based on domain affinity score calculated using:
    ρ(w, d) = P(d|w) · (1 - H(w|d) / log(N))
    
    Where:
    - P(d|w) is the conditional probability of domain d given word w
    - H(w|d) is the entropy of word w with respect to domain d
    - N is the number of domain classes
    """
    
    def __init__(self, threshold: float = 0.3):
        """
        Args:
            threshold: Threshold for masking decision (⊺1 in the paper)
        """
        self.threshold = threshold
        self.stop_words = set(stopwords.words('english'))
        self.word_domain_counts: Dict[str, Dict[str, int]] = defaultdict(lambda: defaultdict(int))
        self.domain_word_counts: Dict[str, Counter] = defaultdict(Counter)
        self.total_words_per_domain: Dict[str, int] = defaultdict(int)
        self.vocabulary: Set[str] = set()
        
    def _tokenize(self, text: str) -> List[str]:
        """Simple tokenization with stopword removal."""
        words = nltk.word_tokenize(text.lower())
        return [w for w in words if w.isalpha() and w not in self.stop_words]
    
    def fit(self, source_reviews: List[str], target_reviews: List[str], 
            source_domain: str = "source", target_domain: str = "target"):
        """
        Fit the masker on source and target domain reviews.
        
        Args:
            source_reviews: List of reviews from source domain
            target_reviews: List of reviews from target domain
            source_domain: Name of source domain
            target_domain: Name of target domain
        """
        self.source_domain = source_domain
        self.target_domain = target_domain
        self.domains = [source_domain, target_domain]
        
        # Count word frequencies per domain
        for review in source_reviews:
            words = self._tokenize(review)
            for word in words:
                self.word_domain_counts[word][source_domain] += 1
                self.domain_word_counts[source_domain][word] += 1
                self.vocabulary.add(word)
            self.total_words_per_domain[source_domain] += len(words)
            
        for review in target_reviews:
            words = self._tokenize(review)
            for word in words:
                self.word_domain_counts[word][target_domain] += 1
                self.domain_word_counts[target_domain][word] += 1
                self.vocabulary.add(word)
            self.total_words_per_domain[target_domain] += len(words)
    
    def _calculate_conditional_probability(self, word: str, domain: str) -> float:
        """Calculate P(d|w) - probability of domain given word."""
        word_count_in_domain = self.word_domain_counts[word][domain]
        total_word_count = sum(self.word_domain_counts[word].values())
        
        if total_word_count == 0:
            return 0.0
        return word_count_in_domain / total_word_count
    
    def _calculate_entropy(self, word: str, domain: str) -> float:
        """Calculate H(w|d) - entropy of word with respect to domain."""
        word_counts = self.word_domain_counts[word]
        total = sum(word_counts.values())
        
        if total == 0:
            return 0.0
            
        entropy = 0.0
        for d in self.domains:
            p = word_counts[d] / total if total > 0 else 0
            if p > 0:
                entropy -= p * np.log2(p)
        return entropy
    
    def _calculate_affinity_score(self, word: str, domain: str) -> float:
        """
        Calculate domain affinity score: ρ(w, d) = P(d|w) · (1 - H(w|d) / log(N))
        """
        p_d_given_w = self._calculate_conditional_probability(word, domain)
        entropy = self._calculate_entropy(word, domain)
        n_domains = len(self.domains)
        
        if n_domains <= 1:
            return p_d_given_w
            
        log_n = np.log(n_domains)
        affinity = p_d_given_w * (1 - entropy / log_n) if log_n > 0 else p_d_given_w
        return affinity
    
    def _calculate_masking_score(self, word: str) -> float:
        """
        Calculate heuristic masking score: M1(w, S, T) = ρ(w, S) - ρ(w, T)
        """
        source_affinity = self._calculate_affinity_score(word, self.source_domain)
        target_affinity = self._calculate_affinity_score(word, self.target_domain)
        return source_affinity - target_affinity
    
    def mask(self, review: str) -> Tuple[str, List[str]]:
        """
        Apply heuristic masking to a review.
        
        Args:
            review: Input review text
            
        Returns:
            Tuple of (masked_review, list of masked words)
        """
        words = nltk.word_tokenize(review)
        masked_words = []
        result_words = []
        
        for word in words:
            word_lower = word.lower()
            if word_lower.isalpha() and word_lower not in self.stop_words:
                masking_score = self._calculate_masking_score(word_lower)
                if masking_score > self.threshold:
                    result_words.append("[MASK]")
                    masked_words.append(word)
                else:
                    result_words.append(word)
            else:
                result_words.append(word)
                
        return " ".join(result_words), masked_words


class ContextualMasker:
    """
    Step 2: Contextual Masking
    
    Masks words based on attention weights from a domain classifier.
    Uses BERT to get contextual embeddings and attention scores.
    """
    
    def __init__(self, threshold_percentile: float = 50.0, device: str = None):
        """
        Args:
            threshold_percentile: Percentile threshold for masking (⊺2 in the paper)
            device: Device to use for computation
        """
        self.threshold_percentile = threshold_percentile
        self.device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
        
        # Load BERT for attention-based masking
        self.tokenizer = BertTokenizer.from_pretrained('bert-base-uncased')
        self.bert = BertModel.from_pretrained('bert-base-uncased', output_attentions=True)
        self.bert.to(self.device)
        self.bert.eval()
        
        # Domain classifier components
        self.domain_classifier = None
        self.context_vector = None
        
    def fit(self, source_reviews: List[str], target_reviews: List[str]):
        """
        Fit the contextual masker by training a simple domain classifier.
        
        Args:
            source_reviews: Reviews from source domain
            target_reviews: Reviews from target domain
        """
        # Create domain classification dataset
        all_reviews = source_reviews + target_reviews
        labels = [0] * len(source_reviews) + [1] * len(target_reviews)
        
        # Get BERT embeddings for all reviews
        embeddings = []
        for review in tqdm(all_reviews, desc="Computing embeddings for domain classifier"):
            with torch.no_grad():
                inputs = self.tokenizer(review, return_tensors='pt', 
                                        truncation=True, max_length=512, padding=True)
                inputs = {k: v.to(self.device) for k, v in inputs.items()}
                outputs = self.bert(**inputs)
                # Use [CLS] token embedding
                cls_embedding = outputs.last_hidden_state[:, 0, :].cpu().numpy()
                embeddings.append(cls_embedding[0])
        
        embeddings = np.array(embeddings)
        labels = np.array(labels)
        
        # Train simple logistic regression as domain classifier
        from sklearn.linear_model import LogisticRegression
        self.domain_classifier = LogisticRegression(max_iter=1000)
        self.domain_classifier.fit(embeddings, labels)
        
        # Context vector is the classifier weights (emphasizes domain-discriminative features)
        self.context_vector = torch.tensor(
            self.domain_classifier.coef_[0], dtype=torch.float32
        ).to(self.device)
        
    def _get_attention_scores(self, review: str) -> Tuple[List[str], np.ndarray]:
        """
        Get attention-based domain specificity scores for each token.
        
        Returns:
            Tuple of (tokens, attention_scores)
        """
        inputs = self.tokenizer(review, return_tensors='pt', 
                               truncation=True, max_length=512, padding=True)
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        
        with torch.no_grad():
            outputs = self.bert(**inputs)
            
            # Get token embeddings
            token_embeddings = outputs.last_hidden_state[0]  # [seq_len, hidden_dim]
            
            # Calculate attention scores using context vector
            # α_i = v_i^T · c (Equation 4 in paper)
            if self.context_vector is not None:
                attention_scores = torch.matmul(token_embeddings, self.context_vector)
            else:
                # Fallback: use mean attention from last layer
                attentions = outputs.attentions[-1]  # Last layer attention
                attention_scores = attentions[0].mean(dim=0).mean(dim=0)  # Average over heads and positions
            
            # Apply softmax to get attention weights (Equation 5)
            attention_weights = torch.softmax(attention_scores, dim=0)
            
        tokens = self.tokenizer.convert_ids_to_tokens(inputs['input_ids'][0])
        return tokens, attention_weights.cpu().numpy()
    
    def mask(self, review: str) -> Tuple[str, List[str]]:
        """
        Apply contextual masking to a review.
        
        Args:
            review: Input review text (possibly already partially masked)
            
        Returns:
            Tuple of (masked_review, list of newly masked words)
        """
        tokens, attention_weights = self._get_attention_scores(review)
        
        # Calculate threshold based on percentile
        threshold = np.percentile(attention_weights, self.threshold_percentile)
        
        masked_tokens = []
        newly_masked = []
        
        for token, weight in zip(tokens, attention_weights):
            # Skip special tokens
            if token in ['[CLS]', '[SEP]', '[PAD]']:
                continue
            # Skip already masked tokens
            if token == '[MASK]':
                masked_tokens.append('[MASK]')
                continue
            # Skip subword tokens (starting with ##)
            if token.startswith('##'):
                masked_tokens.append(token)
                continue
                
            # Mask if attention weight exceeds threshold (domain-specific)
            if weight >= threshold:
                masked_tokens.append('[MASK]')
                newly_masked.append(token)
            else:
                masked_tokens.append(token)
        
        # Reconstruct text from tokens
        masked_text = self.tokenizer.convert_tokens_to_string(masked_tokens)
        return masked_text, newly_masked


class TwoStepMasker:
    """
    Complete Phase I: Two-Step Masking
    
    Combines heuristic masking and contextual masking to remove
    source-domain-specific cues from reviews.
    """
    
    def __init__(self, 
                 heuristic_threshold: float = 0.3,
                 contextual_threshold_percentile: float = 50.0,
                 device: str = None):
        """
        Args:
            heuristic_threshold: Threshold for heuristic masking (⊺1)
            contextual_threshold_percentile: Percentile threshold for contextual masking (⊺2)
            device: Device for computation
        """
        self.heuristic_masker = HeuristicMasker(threshold=heuristic_threshold)
        self.contextual_masker = ContextualMasker(
            threshold_percentile=contextual_threshold_percentile,
            device=device
        )
        self.is_fitted = False
        
    def fit(self, source_reviews: List[str], target_reviews: List[str],
            source_domain: str = "source", target_domain: str = "target"):
        """
        Fit both maskers on the source and target domain data.
        
        Args:
            source_reviews: Reviews from source domain
            target_reviews: Reviews from target domain
            source_domain: Name of source domain
            target_domain: Name of target domain
        """
        print("Fitting heuristic masker...")
        self.heuristic_masker.fit(source_reviews, target_reviews, 
                                   source_domain, target_domain)
        
        print("Fitting contextual masker...")
        self.contextual_masker.fit(source_reviews, target_reviews)
        
        self.is_fitted = True
        
    def mask(self, review: str) -> Tuple[str, Dict[str, List[str]]]:
        """
        Apply two-step masking to a review.
        
        Args:
            review: Input review text
            
        Returns:
            Tuple of (fully_masked_review, dict with masked words from each step)
        """
        if not self.is_fitted:
            raise RuntimeError("TwoStepMasker must be fitted before masking")
        
        # Step 1: Heuristic masking
        heuristic_masked, heuristic_words = self.heuristic_masker.mask(review)
        
        # Step 2: Contextual masking
        final_masked, contextual_words = self.contextual_masker.mask(heuristic_masked)
        
        masked_info = {
            'heuristic': heuristic_words,
            'contextual': contextual_words
        }
        
        return final_masked, masked_info
    
    def mask_batch(self, reviews: List[str], show_progress: bool = True) -> List[Tuple[str, Dict]]:
        """
        Apply two-step masking to a batch of reviews.
        
        Args:
            reviews: List of review texts
            show_progress: Whether to show progress bar
            
        Returns:
            List of (masked_review, masked_info) tuples
        """
        results = []
        iterator = tqdm(reviews, desc="Masking reviews") if show_progress else reviews
        
        for review in iterator:
            masked_review, masked_info = self.mask(review)
            results.append((masked_review, masked_info))
            
        return results
