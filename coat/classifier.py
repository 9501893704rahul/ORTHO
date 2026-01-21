"""
Phase III: Training and Prediction Module

This module implements the Bi-LSTM classifier for fake review detection.
The classifier is trained on counterfactual representations and predicts
labels for target domain reviews in a zero-shot manner.
"""

import numpy as np
from typing import List, Tuple, Optional, Dict
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sentence_transformers import SentenceTransformer
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, classification_report
from tqdm import tqdm


class BiLSTMClassifier(nn.Module):
    """
    Bi-directional LSTM classifier for fake review detection.
    
    Architecture:
    - Embedding layer (uses pre-computed SBERT embeddings)
    - Bi-LSTM layer with 32 units
    - Dropout (30%)
    - Fully connected output layer
    """
    
    def __init__(self, 
                 input_dim: int = 384,  # SBERT all-MiniLM-L6-v2 dimension
                 hidden_dim: int = 32,
                 num_layers: int = 1,
                 dropout: float = 0.3,
                 num_classes: int = 2):
        """
        Args:
            input_dim: Dimension of input embeddings
            hidden_dim: Number of LSTM hidden units
            num_layers: Number of LSTM layers
            dropout: Dropout probability
            num_classes: Number of output classes (2 for fake/real)
        """
        super(BiLSTMClassifier, self).__init__()
        
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        
        # Bi-LSTM layer
        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0
        )
        
        # Dropout layer
        self.dropout = nn.Dropout(dropout)
        
        # Fully connected layer (bidirectional doubles the hidden dim)
        self.fc = nn.Linear(hidden_dim * 2, num_classes)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.
        
        Args:
            x: Input tensor of shape (batch_size, seq_len, input_dim)
               or (batch_size, input_dim) for single embeddings
               
        Returns:
            Output logits of shape (batch_size, num_classes)
        """
        # Add sequence dimension if not present
        if x.dim() == 2:
            x = x.unsqueeze(1)  # (batch_size, 1, input_dim)
        
        # LSTM forward pass
        lstm_out, (hidden, cell) = self.lstm(x)
        
        # Concatenate final hidden states from both directions
        # hidden shape: (num_layers * 2, batch_size, hidden_dim)
        hidden_forward = hidden[-2, :, :]  # Last forward layer
        hidden_backward = hidden[-1, :, :]  # Last backward layer
        hidden_concat = torch.cat((hidden_forward, hidden_backward), dim=1)
        
        # Apply dropout
        out = self.dropout(hidden_concat)
        
        # Fully connected layer
        out = self.fc(out)
        
        return out


class FakeReviewClassifier:
    """
    Complete classifier wrapper for fake review detection.
    
    Handles:
    - Embedding computation using SBERT
    - Training on counterfactual representations
    - Zero-shot prediction on target domain
    - Evaluation metrics computation
    """
    
    def __init__(self,
                 hidden_dim: int = 32,
                 dropout: float = 0.3,
                 learning_rate: float = 0.001,
                 device: str = None):
        """
        Args:
            hidden_dim: LSTM hidden dimension
            dropout: Dropout rate
            learning_rate: Learning rate for Adam optimizer
            device: Device for computation
        """
        self.device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
        self.hidden_dim = hidden_dim
        self.dropout = dropout
        self.learning_rate = learning_rate
        
        # SBERT for embeddings
        self.sbert = SentenceTransformer('all-MiniLM-L6-v2')
        self.sbert.to(self.device)
        
        # Get embedding dimension
        self.embedding_dim = self.sbert.get_sentence_embedding_dimension()
        
        # Initialize classifier
        self.model = BiLSTMClassifier(
            input_dim=self.embedding_dim,
            hidden_dim=hidden_dim,
            dropout=dropout
        ).to(self.device)
        
        self.criterion = nn.CrossEntropyLoss()
        self.optimizer = optim.Adam(self.model.parameters(), lr=learning_rate)
        
        self.training_history = []
        
    def _get_embeddings(self, texts: List[str], show_progress: bool = False) -> np.ndarray:
        """Get SBERT embeddings for texts."""
        return self.sbert.encode(texts, convert_to_numpy=True, show_progress_bar=show_progress)
    
    def train(self,
              train_texts: List[str],
              train_labels: List[int],
              train_embeddings: Optional[np.ndarray] = None,
              epochs: int = 100,
              batch_size: int = 32,
              validation_split: float = 0.1,
              show_progress: bool = True) -> Dict[str, List[float]]:
        """
        Train the classifier on counterfactual representations.
        
        Args:
            train_texts: Training texts (counterfactuals)
            train_labels: Training labels (0=real, 1=fake)
            train_embeddings: Pre-computed embeddings (optional, uses aligned embeddings from OPA)
            epochs: Number of training epochs
            batch_size: Training batch size
            validation_split: Fraction of data for validation
            show_progress: Whether to show progress
            
        Returns:
            Training history dictionary
        """
        # Get embeddings
        if train_embeddings is None:
            print("Computing embeddings for training data...")
            embeddings = self._get_embeddings(train_texts, show_progress=True)
        else:
            embeddings = train_embeddings
            
        # Convert to tensors
        X = torch.tensor(embeddings, dtype=torch.float32)
        y = torch.tensor(train_labels, dtype=torch.long)
        
        # Split into train/validation
        n_samples = len(X)
        n_val = int(n_samples * validation_split)
        indices = torch.randperm(n_samples)
        
        train_indices = indices[n_val:]
        val_indices = indices[:n_val]
        
        X_train, y_train = X[train_indices], y[train_indices]
        X_val, y_val = X[val_indices], y[val_indices]
        
        # Create data loaders
        train_dataset = TensorDataset(X_train, y_train)
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
        
        # Training loop
        history = {'train_loss': [], 'train_acc': [], 'val_loss': [], 'val_acc': []}
        
        iterator = range(epochs)
        if show_progress:
            iterator = tqdm(iterator, desc="Training")
            
        self.model.train()
        for epoch in iterator:
            epoch_loss = 0.0
            epoch_correct = 0
            epoch_total = 0
            
            for batch_X, batch_y in train_loader:
                batch_X = batch_X.to(self.device)
                batch_y = batch_y.to(self.device)
                
                # Forward pass
                self.optimizer.zero_grad()
                outputs = self.model(batch_X)
                loss = self.criterion(outputs, batch_y)
                
                # Backward pass
                loss.backward()
                self.optimizer.step()
                
                # Track metrics
                epoch_loss += loss.item() * batch_X.size(0)
                _, predicted = torch.max(outputs, 1)
                epoch_correct += (predicted == batch_y).sum().item()
                epoch_total += batch_y.size(0)
            
            # Epoch metrics
            train_loss = epoch_loss / epoch_total
            train_acc = epoch_correct / epoch_total
            
            # Validation
            val_loss, val_acc = self._evaluate(X_val, y_val)
            
            history['train_loss'].append(train_loss)
            history['train_acc'].append(train_acc)
            history['val_loss'].append(val_loss)
            history['val_acc'].append(val_acc)
            
            if show_progress:
                iterator.set_postfix({
                    'loss': f'{train_loss:.4f}',
                    'acc': f'{train_acc:.4f}',
                    'val_loss': f'{val_loss:.4f}',
                    'val_acc': f'{val_acc:.4f}'
                })
        
        self.training_history = history
        return history
    
    def _evaluate(self, X: torch.Tensor, y: torch.Tensor) -> Tuple[float, float]:
        """Evaluate model on given data."""
        self.model.eval()
        with torch.no_grad():
            X = X.to(self.device)
            y = y.to(self.device)
            
            outputs = self.model(X)
            loss = self.criterion(outputs, y)
            
            _, predicted = torch.max(outputs, 1)
            accuracy = (predicted == y).sum().item() / y.size(0)
            
        self.model.train()
        return loss.item(), accuracy
    
    def predict(self, 
                texts: List[str],
                embeddings: Optional[np.ndarray] = None,
                return_proba: bool = False) -> np.ndarray:
        """
        Predict labels for texts (zero-shot on target domain).
        
        Args:
            texts: Texts to classify
            embeddings: Pre-computed embeddings (optional)
            return_proba: Whether to return probabilities instead of labels
            
        Returns:
            Predicted labels or probabilities
        """
        # Get embeddings
        if embeddings is None:
            embeddings = self._get_embeddings(texts)
            
        X = torch.tensor(embeddings, dtype=torch.float32).to(self.device)
        
        self.model.eval()
        with torch.no_grad():
            outputs = self.model(X)
            
            if return_proba:
                proba = torch.softmax(outputs, dim=1)
                return proba.cpu().numpy()
            else:
                _, predicted = torch.max(outputs, 1)
                return predicted.cpu().numpy()
    
    def evaluate(self,
                 texts: List[str],
                 true_labels: List[int],
                 embeddings: Optional[np.ndarray] = None) -> Dict[str, float]:
        """
        Evaluate classifier on target domain data.
        
        Args:
            texts: Target domain texts
            true_labels: True labels for target texts
            embeddings: Pre-computed embeddings (optional)
            
        Returns:
            Dictionary of evaluation metrics
        """
        predictions = self.predict(texts, embeddings=embeddings)
        
        metrics = {
            'accuracy': accuracy_score(true_labels, predictions),
            'f1_score': f1_score(true_labels, predictions, average='weighted'),
            'precision': precision_score(true_labels, predictions, average='weighted'),
            'recall': recall_score(true_labels, predictions, average='weighted'),
            'f1_macro': f1_score(true_labels, predictions, average='macro'),
            'f1_fake': f1_score(true_labels, predictions, pos_label=1),
            'f1_real': f1_score(true_labels, predictions, pos_label=0)
        }
        
        return metrics
    
    def get_classification_report(self,
                                   texts: List[str],
                                   true_labels: List[int],
                                   embeddings: Optional[np.ndarray] = None) -> str:
        """
        Get detailed classification report.
        
        Args:
            texts: Target domain texts
            true_labels: True labels
            embeddings: Pre-computed embeddings (optional)
            
        Returns:
            Classification report string
        """
        predictions = self.predict(texts, embeddings=embeddings)
        return classification_report(
            true_labels, predictions,
            target_names=['Real', 'Fake'],
            digits=4
        )
    
    def save(self, path: str):
        """Save model to file."""
        torch.save({
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'hidden_dim': self.hidden_dim,
            'dropout': self.dropout,
            'embedding_dim': self.embedding_dim,
            'training_history': self.training_history
        }, path)
        print(f"Model saved to {path}")
        
    def load(self, path: str):
        """Load model from file."""
        checkpoint = torch.load(path, map_location=self.device)
        
        self.model = BiLSTMClassifier(
            input_dim=checkpoint['embedding_dim'],
            hidden_dim=checkpoint['hidden_dim'],
            dropout=checkpoint['dropout']
        ).to(self.device)
        
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.training_history = checkpoint.get('training_history', [])
        
        print(f"Model loaded from {path}")
