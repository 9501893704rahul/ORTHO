"""
Phase II: Counterfactual Generation Module

This module implements counterfactual generation through:
1. BERT-based mask infilling - fills masked tokens using target domain vocabulary
2. Orthogonal Procrustes Alignment (OPA) - aligns counterfactuals towards target domain
"""

import numpy as np
from typing import List, Tuple, Optional, Dict
import torch
from transformers import (
    BertTokenizer, 
    BertForMaskedLM,
    DataCollatorForLanguageModeling,
    Trainer,
    TrainingArguments
)
from sentence_transformers import SentenceTransformer
from scipy.linalg import orthogonal_procrustes
from scipy.spatial.distance import cosine
from itertools import product
from tqdm import tqdm
import os
import tempfile


class MaskInfiller:
    """
    BERT-based mask infilling for counterfactual generation.
    
    Fine-tunes BERT on target domain vocabulary, then uses it to
    fill masked tokens in source domain reviews.
    """
    
    def __init__(self, 
                 model_name: str = 'bert-base-uncased',
                 top_k: int = 10,
                 device: str = None):
        """
        Args:
            model_name: Pre-trained BERT model to use
            top_k: Number of top predictions to consider for each mask
            device: Device for computation
        """
        self.model_name = model_name
        self.top_k = top_k
        self.device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
        
        self.tokenizer = BertTokenizer.from_pretrained(model_name)
        self.model = BertForMaskedLM.from_pretrained(model_name)
        self.model.to(self.device)
        
        # SBERT for semantic similarity
        self.sbert = SentenceTransformer('all-MiniLM-L6-v2')
        self.sbert.to(self.device)
        
        self.is_fine_tuned = False
        
    def fine_tune_on_target(self, 
                            target_reviews: List[str],
                            epochs: int = 1,
                            batch_size: int = 16,
                            learning_rate: float = 3e-5,
                            mlm_probability: float = 0.2):
        """
        Fine-tune BERT on target domain to learn target vocabulary.
        
        Args:
            target_reviews: Reviews from target domain
            epochs: Number of training epochs
            batch_size: Training batch size
            learning_rate: Learning rate for optimizer
            mlm_probability: Probability of masking tokens during training
        """
        print(f"Fine-tuning BERT on {len(target_reviews)} target domain reviews...")
        
        # Tokenize target reviews
        encodings = self.tokenizer(
            target_reviews,
            truncation=True,
            padding=True,
            max_length=512,
            return_tensors='pt'
        )
        
        # Create dataset
        class ReviewDataset(torch.utils.data.Dataset):
            def __init__(self, encodings):
                self.encodings = encodings
                
            def __len__(self):
                return len(self.encodings['input_ids'])
            
            def __getitem__(self, idx):
                return {key: val[idx] for key, val in self.encodings.items()}
        
        dataset = ReviewDataset(encodings)
        
        # Data collator for MLM
        data_collator = DataCollatorForLanguageModeling(
            tokenizer=self.tokenizer,
            mlm=True,
            mlm_probability=mlm_probability
        )
        
        # Training arguments
        with tempfile.TemporaryDirectory() as tmp_dir:
            training_args = TrainingArguments(
                output_dir=tmp_dir,
                num_train_epochs=epochs,
                per_device_train_batch_size=batch_size,
                learning_rate=learning_rate,
                weight_decay=0.01,
                logging_steps=100,
                save_strategy="no",
                report_to="none"
            )
            
            # Trainer
            trainer = Trainer(
                model=self.model,
                args=training_args,
                train_dataset=dataset,
                data_collator=data_collator
            )
            
            trainer.train()
        
        self.is_fine_tuned = True
        print("Fine-tuning complete!")
        
    def _get_mask_predictions(self, text: str) -> List[Tuple[int, List[Tuple[str, float]]]]:
        """
        Get top-k predictions for each [MASK] token in the text.
        
        Returns:
            List of (mask_position, [(token, score), ...]) tuples
        """
        inputs = self.tokenizer(text, return_tensors='pt', truncation=True, max_length=512)
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        
        # Find mask positions
        mask_token_id = self.tokenizer.mask_token_id
        mask_positions = (inputs['input_ids'][0] == mask_token_id).nonzero(as_tuple=True)[0]
        
        if len(mask_positions) == 0:
            return []
        
        with torch.no_grad():
            outputs = self.model(**inputs)
            predictions = outputs.logits
        
        results = []
        for pos in mask_positions:
            pos = pos.item()
            # Get top-k predictions for this position
            probs = torch.softmax(predictions[0, pos], dim=-1)
            top_k_probs, top_k_indices = torch.topk(probs, self.top_k)
            
            tokens_scores = [
                (self.tokenizer.decode([idx.item()]).strip(), prob.item())
                for idx, prob in zip(top_k_indices, top_k_probs)
            ]
            results.append((pos, tokens_scores))
            
        return results
    
    def _select_best_permutation(self, 
                                  original_text: str,
                                  masked_text: str,
                                  mask_predictions: List[Tuple[int, List[Tuple[str, float]]]],
                                  max_permutations: int = 100) -> str:
        """
        Select the best permutation of filled masks using SBERT similarity.
        
        Args:
            original_text: Original unmasked text
            masked_text: Text with [MASK] tokens
            mask_predictions: Predictions for each mask position
            max_permutations: Maximum number of permutations to evaluate
            
        Returns:
            Best filled text based on semantic similarity
        """
        if not mask_predictions:
            return masked_text
            
        # Get original embedding
        original_embedding = self.sbert.encode(original_text, convert_to_tensor=True)
        
        # Generate permutations
        # Limit to top-3 predictions per mask to avoid combinatorial explosion
        limited_predictions = [
            [(token, score) for token, score in preds[:3]]
            for _, preds in mask_predictions
        ]
        
        # Generate all permutations
        all_tokens = [[t for t, _ in preds] for preds in limited_predictions]
        permutations = list(product(*all_tokens))
        
        # Limit number of permutations
        if len(permutations) > max_permutations:
            # Sample based on scores
            permutations = permutations[:max_permutations]
        
        best_text = masked_text
        best_similarity = -1
        
        for perm in permutations:
            # Fill masks with this permutation
            filled_text = masked_text
            for token in perm:
                filled_text = filled_text.replace('[MASK]', token, 1)
            
            # Calculate similarity
            filled_embedding = self.sbert.encode(filled_text, convert_to_tensor=True)
            similarity = torch.nn.functional.cosine_similarity(
                original_embedding.unsqueeze(0),
                filled_embedding.unsqueeze(0)
            ).item()
            
            if similarity > best_similarity:
                best_similarity = similarity
                best_text = filled_text
                
        return best_text
    
    def infill(self, original_text: str, masked_text: str) -> str:
        """
        Fill masked tokens in the text using BERT predictions.
        
        Args:
            original_text: Original unmasked text (for semantic comparison)
            masked_text: Text with [MASK] tokens
            
        Returns:
            Text with masks filled
        """
        mask_predictions = self._get_mask_predictions(masked_text)
        
        if not mask_predictions:
            return masked_text
            
        filled_text = self._select_best_permutation(
            original_text, masked_text, mask_predictions
        )
        
        return filled_text
    
    def infill_batch(self, 
                     original_texts: List[str],
                     masked_texts: List[str],
                     show_progress: bool = True) -> List[str]:
        """
        Fill masks for a batch of texts.
        
        Args:
            original_texts: Original unmasked texts
            masked_texts: Texts with [MASK] tokens
            show_progress: Whether to show progress bar
            
        Returns:
            List of filled texts
        """
        results = []
        iterator = zip(original_texts, masked_texts)
        if show_progress:
            iterator = tqdm(list(iterator), desc="Infilling masks")
            
        for original, masked in iterator:
            filled = self.infill(original, masked)
            results.append(filled)
            
        return results


class OrthogonalProcrustesAligner:
    """
    Orthogonal Procrustes Alignment (OPA) for domain adaptation.
    
    Finds the optimal orthogonal transformation Q* that minimizes
    the Euclidean distance between counterfactual and target embeddings:
    
    Q* = argmin_Q ||QX - Y||_F  subject to Q^T Q = I
    """
    
    def __init__(self, device: str = None):
        """
        Args:
            device: Device for computation
        """
        self.device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
        self.sbert = SentenceTransformer('all-MiniLM-L6-v2')
        self.sbert.to(self.device)
        
        self.transformation_matrix = None
        self.target_mean = None
        self.source_mean = None
        
    def fit(self, 
            counterfactual_texts: List[str],
            target_texts: List[str]):
        """
        Fit the Procrustes alignment by finding optimal transformation.
        
        Args:
            counterfactual_texts: Initial counterfactual texts (rC1)
            target_texts: Target domain texts
        """
        print("Computing embeddings for Procrustes alignment...")
        
        # Get embeddings
        cf_embeddings = self.sbert.encode(counterfactual_texts, 
                                          convert_to_numpy=True,
                                          show_progress_bar=True)
        target_embeddings = self.sbert.encode(target_texts,
                                              convert_to_numpy=True,
                                              show_progress_bar=True)
        
        # Center the embeddings
        self.source_mean = np.mean(cf_embeddings, axis=0)
        self.target_mean = np.mean(target_embeddings, axis=0)
        
        X_centered = cf_embeddings - self.source_mean
        Y_centered = target_embeddings - self.target_mean
        
        # Handle dimension mismatch by using subset
        n_samples = min(len(X_centered), len(Y_centered))
        X_subset = X_centered[:n_samples]
        Y_subset = Y_centered[:n_samples]
        
        # Compute optimal orthogonal transformation using SVD
        # Q* = VU^T where USV^T = Y^T X
        print("Computing Procrustes transformation...")
        R, scale = orthogonal_procrustes(X_subset, Y_subset)
        
        self.transformation_matrix = R
        print(f"Procrustes alignment fitted with scale: {scale:.4f}")
        
    def transform(self, texts: List[str]) -> np.ndarray:
        """
        Transform text embeddings using the fitted Procrustes alignment.
        
        Args:
            texts: Texts to transform
            
        Returns:
            Transformed embeddings
        """
        if self.transformation_matrix is None:
            raise RuntimeError("Aligner must be fitted before transform")
            
        embeddings = self.sbert.encode(texts, convert_to_numpy=True)
        
        # Center, transform, and re-center
        centered = embeddings - self.source_mean
        transformed = np.dot(centered, self.transformation_matrix)
        aligned = transformed + self.target_mean
        
        return aligned
    
    def get_aligned_texts(self, texts: List[str]) -> List[str]:
        """
        Note: OPA operates on embeddings, not text directly.
        This method returns the original texts but stores aligned embeddings.
        
        The aligned embeddings are used during classification.
        """
        return texts


class CounterfactualGenerator:
    """
    Complete Phase II: Counterfactual Generation
    
    Combines BERT-based mask infilling with Orthogonal Procrustes Alignment
    to generate domain-adapted counterfactual representations.
    """
    
    def __init__(self,
                 model_name: str = 'bert-base-uncased',
                 top_k: int = 10,
                 device: str = None):
        """
        Args:
            model_name: BERT model for mask infilling
            top_k: Number of top predictions per mask
            device: Device for computation
        """
        self.device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
        
        self.infiller = MaskInfiller(model_name=model_name, top_k=top_k, device=self.device)
        self.aligner = OrthogonalProcrustesAligner(device=self.device)
        
        self.initial_counterfactuals = None  # rC1
        self.final_counterfactuals = None    # rC2
        self.aligned_embeddings = None
        
    def fit(self, target_reviews: List[str], epochs: int = 1):
        """
        Fit the generator on target domain data.
        
        Args:
            target_reviews: Reviews from target domain
            epochs: Number of fine-tuning epochs for BERT
        """
        self.target_reviews = target_reviews
        self.infiller.fine_tune_on_target(target_reviews, epochs=epochs)
        
    def generate(self,
                 original_reviews: List[str],
                 masked_reviews: List[str],
                 labels: List[int],
                 show_progress: bool = True) -> Tuple[List[str], List[int], np.ndarray]:
        """
        Generate counterfactual representations.
        
        Args:
            original_reviews: Original source domain reviews
            masked_reviews: Masked versions of source reviews
            labels: Labels for source reviews
            show_progress: Whether to show progress
            
        Returns:
            Tuple of (counterfactual_texts, labels, aligned_embeddings)
        """
        # Step 1: BERT mask infilling -> Initial counterfactuals (rC1)
        print("Step 1: Generating initial counterfactuals via BERT mask infilling...")
        self.initial_counterfactuals = self.infiller.infill_batch(
            original_reviews, masked_reviews, show_progress=show_progress
        )
        
        # Step 2: Orthogonal Procrustes Alignment -> Final counterfactuals (rC2)
        print("Step 2: Applying Orthogonal Procrustes Alignment...")
        self.aligner.fit(self.initial_counterfactuals, self.target_reviews)
        
        # Get aligned embeddings
        self.aligned_embeddings = self.aligner.transform(self.initial_counterfactuals)
        
        # Final counterfactuals are the infilled texts (embeddings are aligned separately)
        self.final_counterfactuals = self.initial_counterfactuals
        
        return self.final_counterfactuals, labels, self.aligned_embeddings
    
    def get_embeddings(self, texts: List[str], aligned: bool = True) -> np.ndarray:
        """
        Get embeddings for texts, optionally with Procrustes alignment.
        
        Args:
            texts: Texts to embed
            aligned: Whether to apply Procrustes alignment
            
        Returns:
            Embeddings array
        """
        if aligned and self.aligner.transformation_matrix is not None:
            return self.aligner.transform(texts)
        else:
            return self.aligner.sbert.encode(texts, convert_to_numpy=True)
