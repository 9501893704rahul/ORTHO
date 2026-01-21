"""
Data Loading Utilities for COAT Framework

Provides functions to load benchmark datasets used in the paper:
- Deceptive Opinion Spam Corpus (Hotels) - Li et al., 2014
- Yelp Labeled Dataset - Rayana & Akoglu, 2015
- Sample/Synthetic data for testing
"""

import os
import json
import requests
import zipfile
import tarfile
from typing import List, Tuple, Dict, Optional
from dataclasses import dataclass
import numpy as np


@dataclass
class DatasetInfo:
    """Container for dataset information."""
    reviews: List[str]
    labels: List[int]  # 0 = real, 1 = fake
    domain: str
    source: str
    
    def __len__(self):
        return len(self.reviews)
    
    def get_stats(self) -> Dict:
        """Get dataset statistics."""
        n_fake = sum(self.labels)
        n_real = len(self.labels) - n_fake
        return {
            'total': len(self.reviews),
            'fake': n_fake,
            'real': n_real,
            'fake_ratio': n_fake / len(self.labels) if self.labels else 0
        }
    
    def split(self, train_ratio: float = 0.8, seed: int = 42) -> Tuple['DatasetInfo', 'DatasetInfo']:
        """Split dataset into train and test sets."""
        np.random.seed(seed)
        indices = np.random.permutation(len(self.reviews))
        split_idx = int(len(indices) * train_ratio)
        
        train_indices = indices[:split_idx]
        test_indices = indices[split_idx:]
        
        train_data = DatasetInfo(
            reviews=[self.reviews[i] for i in train_indices],
            labels=[self.labels[i] for i in train_indices],
            domain=self.domain,
            source=self.source
        )
        
        test_data = DatasetInfo(
            reviews=[self.reviews[i] for i in test_indices],
            labels=[self.labels[i] for i in test_indices],
            domain=self.domain,
            source=self.source
        )
        
        return train_data, test_data


def load_deceptive_opinion_spam(data_dir: str = "./data/deceptive_opinion_spam",
                                 download: bool = True) -> DatasetInfo:
    """
    Load the Deceptive Opinion Spam Corpus (Hotel Reviews).
    
    This dataset contains 1600 hotel reviews:
    - 800 truthful reviews from TripAdvisor
    - 800 deceptive reviews from Amazon Mechanical Turk
    
    Reference: Ott et al., 2011; Li et al., 2014
    
    Args:
        data_dir: Directory to store/load data
        download: Whether to download if not present
        
    Returns:
        DatasetInfo object with reviews and labels
    """
    os.makedirs(data_dir, exist_ok=True)
    
    reviews = []
    labels = []
    
    # Check if data exists
    positive_dir = os.path.join(data_dir, "positive_polarity")
    negative_dir = os.path.join(data_dir, "negative_polarity")
    
    if not os.path.exists(positive_dir) and download:
        print("Downloading Deceptive Opinion Spam Corpus...")
        # The dataset is available from multiple sources
        # Using a common mirror
        url = "https://myleott.com/op_spam_v1.4.tar.gz"
        
        try:
            response = requests.get(url, timeout=30)
            tar_path = os.path.join(data_dir, "op_spam.tar.gz")
            
            with open(tar_path, 'wb') as f:
                f.write(response.content)
            
            with tarfile.open(tar_path, 'r:gz') as tar:
                tar.extractall(data_dir)
            
            os.remove(tar_path)
            print("Download complete!")
            
        except Exception as e:
            print(f"Could not download dataset: {e}")
            print("Please download manually from: https://myleott.com/op_spam_v1.4.tar.gz")
            print("Creating sample data instead...")
            return create_sample_data("hotel", n_samples=200)
    
    # Load data from files
    for polarity in ["positive_polarity", "negative_polarity"]:
        polarity_dir = os.path.join(data_dir, polarity)
        if not os.path.exists(polarity_dir):
            continue
            
        for truthfulness in ["truthful_from_TripAdvisor", "deceptive_from_MTurk"]:
            truth_dir = os.path.join(polarity_dir, truthfulness)
            if not os.path.exists(truth_dir):
                # Try alternative naming
                if "truthful" in truthfulness:
                    truth_dir = os.path.join(polarity_dir, "truthful")
                else:
                    truth_dir = os.path.join(polarity_dir, "deceptive")
            
            if not os.path.exists(truth_dir):
                continue
                
            label = 1 if "deceptive" in truthfulness else 0
            
            for fold in os.listdir(truth_dir):
                fold_dir = os.path.join(truth_dir, fold)
                if not os.path.isdir(fold_dir):
                    continue
                    
                for filename in os.listdir(fold_dir):
                    if filename.endswith('.txt'):
                        filepath = os.path.join(fold_dir, filename)
                        with open(filepath, 'r', encoding='utf-8', errors='ignore') as f:
                            review = f.read().strip()
                            if review:
                                reviews.append(review)
                                labels.append(label)
    
    if not reviews:
        print("No data found. Creating sample data...")
        return create_sample_data("hotel", n_samples=200)
    
    print(f"Loaded {len(reviews)} hotel reviews")
    return DatasetInfo(
        reviews=reviews,
        labels=labels,
        domain="hotel",
        source="Deceptive Opinion Spam Corpus"
    )


def load_yelp_dataset(data_dir: str = "./data/yelp",
                      domain: str = "restaurant",
                      max_samples: int = None) -> DatasetInfo:
    """
    Load Yelp labeled dataset.
    
    Note: The full Yelp dataset requires manual download due to terms of service.
    This function provides a loader for the processed format.
    
    Args:
        data_dir: Directory containing Yelp data
        domain: Domain to load ('restaurant', 'hotel', etc.)
        max_samples: Maximum number of samples to load
        
    Returns:
        DatasetInfo object
    """
    filepath = os.path.join(data_dir, f"yelp_{domain}.json")
    
    if not os.path.exists(filepath):
        print(f"Yelp dataset not found at {filepath}")
        print("Creating sample restaurant data...")
        return create_sample_data("restaurant", n_samples=max_samples or 200)
    
    reviews = []
    labels = []
    
    with open(filepath, 'r') as f:
        for line in f:
            data = json.loads(line)
            reviews.append(data['text'])
            labels.append(data['label'])
            
            if max_samples and len(reviews) >= max_samples:
                break
    
    return DatasetInfo(
        reviews=reviews,
        labels=labels,
        domain=domain,
        source="Yelp Dataset"
    )


def create_sample_data(domain: str = "hotel", 
                       n_samples: int = 200,
                       seed: int = 42) -> DatasetInfo:
    """
    Create sample/synthetic data for testing the COAT framework.
    
    This generates realistic-looking fake and real reviews for testing purposes.
    
    Args:
        domain: Domain for the reviews ('hotel', 'restaurant', 'product', 'doctor')
        n_samples: Number of samples to generate
        seed: Random seed
        
    Returns:
        DatasetInfo object with synthetic reviews
    """
    np.random.seed(seed)
    
    # Domain-specific templates
    templates = {
        'hotel': {
            'real': [
                "The hotel was {quality}. The room was {room_adj} and the staff was {staff_adj}. {extra}",
                "I stayed at this hotel for {duration}. The {feature} was {quality_adj}. {recommendation}",
                "Overall {rating} experience. The location was {location_adj} and {amenity} was {amenity_adj}.",
                "We had a {experience} stay. The {aspect} could be better but {positive}.",
                "Checked in for a {trip_type}. The hotel {met_expectations}. {detail}",
            ],
            'fake': [
                "This is the BEST hotel EVER! Everything was PERFECT! You MUST stay here! Amazing amazing amazing!",
                "Absolutely wonderful! The staff was incredible! The room was spotless! Best vacation ever!",
                "I cannot say enough good things about this hotel! Perfect in every way! Highly recommend!",
                "Five stars all the way! Nothing negative to say! Best hotel experience of my life!",
                "Wow just wow! This hotel exceeded all expectations! Will definitely come back! Perfect!",
            ]
        },
        'restaurant': {
            'real': [
                "The food was {quality}. We ordered the {dish} which was {dish_adj}. {service_comment}",
                "Visited for {occasion}. The {food_aspect} was {quality_adj}. {wait_comment}",
                "The atmosphere was {atmosphere_adj}. Our server {server_comment}. {recommendation}",
                "We tried the {dish} and {dish2}. The {dish} was {adj1} but the {dish2} was {adj2}.",
                "Good {meal_type} spot. The {feature} stands out. {price_comment}",
            ],
            'fake': [
                "BEST restaurant in town! The food was AMAZING! Service was PERFECT! Must try!",
                "Incredible dining experience! Every dish was perfection! Cannot wait to return!",
                "Five stars! Best meal I've ever had! The chef is a genius! Highly recommend!",
                "Absolutely phenomenal! Everything was delicious! Best restaurant ever!",
                "WOW! This place is incredible! Food was out of this world! Perfect perfect perfect!",
            ]
        },
        'product': {
            'real': [
                "This product is {quality}. It {function_comment}. {durability_comment}",
                "I bought this for {purpose}. It's {quality_adj} for the price. {recommendation}",
                "After using it for {duration}, I can say it's {verdict}. {detail}",
                "The {feature} works {how}. {comparison} {overall}",
                "Decent product. {positive} However, {negative}. {value_comment}",
            ],
            'fake': [
                "BEST product EVER! Changed my life! Everyone needs this! Buy it NOW!",
                "Amazing quality! Perfect in every way! Five stars! Highly recommend!",
                "This product is incredible! Works perfectly! Best purchase ever!",
                "WOW! Exceeded all expectations! Must have product! Perfect!",
                "Absolutely love it! Best thing I've ever bought! Amazing amazing amazing!",
            ]
        },
        'doctor': {
            'real': [
                "Dr. {name} was {quality}. The wait time was {wait_adj}. {treatment_comment}",
                "I've been seeing this doctor for {duration}. {quality_comment} {recommendation}",
                "The office staff was {staff_adj}. Dr. {name} {doctor_comment}. {overall}",
                "Had an appointment for {reason}. The doctor {action}. {followup}",
                "Professional and {adj}. {positive} {concern} {verdict}",
            ],
            'fake': [
                "BEST doctor EVER! Cured me instantly! Everyone should see this doctor! Amazing!",
                "Incredible physician! Perfect bedside manner! Five stars! Highly recommend!",
                "This doctor is a miracle worker! Best medical care ever! Perfect!",
                "WOW! Best doctor in the city! Changed my life! Must see this doctor!",
                "Absolutely phenomenal! Best healthcare experience! Perfect in every way!",
            ]
        }
    }
    
    # Fill-in values
    fill_values = {
        'quality': ['good', 'decent', 'okay', 'nice', 'satisfactory', 'great', 'fine'],
        'quality_adj': ['good', 'decent', 'acceptable', 'nice', 'reasonable'],
        'room_adj': ['clean', 'spacious', 'comfortable', 'small but adequate', 'well-maintained'],
        'staff_adj': ['helpful', 'friendly', 'professional', 'attentive', 'courteous'],
        'duration': ['3 nights', 'a week', 'one night', 'a few days', 'the weekend'],
        'feature': ['breakfast', 'pool', 'gym', 'wifi', 'parking', 'room service'],
        'location_adj': ['convenient', 'central', 'quiet', 'accessible', 'good'],
        'amenity': ['the breakfast', 'the pool', 'the spa', 'room service'],
        'amenity_adj': ['nice', 'good', 'decent', 'okay', 'satisfactory'],
        'experience': ['pleasant', 'nice', 'comfortable', 'good', 'decent'],
        'aspect': ['noise level', 'breakfast options', 'parking', 'wifi speed'],
        'positive': ['the location made up for it', 'staff was very helpful', 'price was fair'],
        'trip_type': ['business trip', 'family vacation', 'weekend getaway', 'conference'],
        'met_expectations': ['met our expectations', 'was as described', 'was decent for the price'],
        'detail': ['Would consider staying again.', 'Good value overall.', 'Served its purpose.'],
        'recommendation': ['Would recommend for budget travelers.', 'Good for short stays.', 'Decent option.'],
        'rating': ['positive', 'good', 'satisfactory', 'decent', 'okay'],
        'extra': ['Breakfast was included.', 'Location was convenient.', 'Good value for money.'],
        'dish': ['pasta', 'steak', 'salad', 'burger', 'fish', 'chicken', 'soup'],
        'dish2': ['appetizer', 'dessert', 'side dish', 'drink'],
        'dish_adj': ['tasty', 'well-prepared', 'flavorful', 'decent', 'good'],
        'occasion': ['dinner', 'lunch', 'a birthday', 'date night', 'brunch'],
        'food_aspect': ['portion size', 'presentation', 'flavor', 'freshness'],
        'atmosphere_adj': ['cozy', 'lively', 'quiet', 'casual', 'nice'],
        'server_comment': ['was attentive', 'could have been faster', 'was friendly', 'was professional'],
        'wait_comment': ['Wait was reasonable.', 'Got seated quickly.', 'Had to wait 20 minutes.'],
        'adj1': ['good', 'tasty', 'okay', 'decent'],
        'adj2': ['a bit bland', 'better', 'disappointing', 'excellent'],
        'meal_type': ['brunch', 'lunch', 'dinner', 'breakfast'],
        'price_comment': ['Prices are fair.', 'A bit pricey but worth it.', 'Good value.'],
        'service_comment': ['Service was good.', 'Our waiter was helpful.', 'Service could improve.'],
        'purpose': ['daily use', 'a gift', 'work', 'travel', 'home use'],
        'function_comment': ['works as expected', 'does the job', 'functions well', 'performs adequately'],
        'durability_comment': ['Seems durable.', 'Time will tell on durability.', 'Built well.'],
        'verdict': ['worth the money', 'a decent purchase', 'okay for the price', 'satisfactory'],
        'how': ['well', 'as described', 'adequately', 'fine'],
        'comparison': ['Similar to other brands.', 'Better than expected.', 'As good as alternatives.'],
        'overall': ['Overall satisfied.', 'Would buy again.', 'Meets expectations.'],
        'negative': ['the size is smaller than expected', 'shipping took long', 'instructions unclear'],
        'value_comment': ['Fair value.', 'You get what you pay for.', 'Decent for the price.'],
        'name': ['Smith', 'Johnson', 'Williams', 'Brown', 'Jones', 'Garcia', 'Miller'],
        'wait_adj': ['reasonable', 'a bit long', 'short', 'acceptable', 'longer than expected'],
        'treatment_comment': ['Treatment was effective.', 'Got the help I needed.', 'Addressed my concerns.'],
        'quality_comment': ['Care has been consistent.', 'Always professional.', 'Knowledgeable physician.'],
        'staff_adj': ['friendly', 'efficient', 'helpful', 'professional', 'organized'],
        'doctor_comment': ['listened to my concerns', 'was thorough', 'explained everything clearly'],
        'reason': ['a checkup', 'a specific concern', 'follow-up', 'consultation'],
        'action': ['was thorough', 'addressed my questions', 'provided good advice'],
        'followup': ['Will return for follow-up.', 'Feeling better now.', 'Treatment is working.'],
        'adj': ['knowledgeable', 'caring', 'thorough', 'experienced'],
        'concern': ['Office could be updated.', 'Parking is limited.', 'Wait times vary.'],
    }
    
    domain_templates = templates.get(domain, templates['hotel'])
    reviews = []
    labels = []
    
    n_real = n_samples // 2
    n_fake = n_samples - n_real
    
    # Generate real reviews
    for _ in range(n_real):
        template = np.random.choice(domain_templates['real'])
        review = template
        
        # Fill in placeholders
        for key, values in fill_values.items():
            placeholder = '{' + key + '}'
            if placeholder in review:
                review = review.replace(placeholder, np.random.choice(values), 1)
        
        reviews.append(review)
        labels.append(0)  # Real
    
    # Generate fake reviews
    for _ in range(n_fake):
        template = np.random.choice(domain_templates['fake'])
        reviews.append(template)
        labels.append(1)  # Fake
    
    # Shuffle
    indices = np.random.permutation(len(reviews))
    reviews = [reviews[i] for i in indices]
    labels = [labels[i] for i in indices]
    
    print(f"Created {len(reviews)} sample {domain} reviews ({n_real} real, {n_fake} fake)")
    
    return DatasetInfo(
        reviews=reviews,
        labels=labels,
        domain=domain,
        source="Synthetic Sample Data"
    )


def load_dataset(name: str, **kwargs) -> DatasetInfo:
    """
    Load a dataset by name.
    
    Args:
        name: Dataset name ('hotel', 'restaurant', 'product', 'doctor', 
              'deceptive_opinion_spam', 'yelp')
        **kwargs: Additional arguments for specific loaders
        
    Returns:
        DatasetInfo object
    """
    loaders = {
        'hotel': lambda: create_sample_data('hotel', **kwargs),
        'restaurant': lambda: create_sample_data('restaurant', **kwargs),
        'product': lambda: create_sample_data('product', **kwargs),
        'doctor': lambda: create_sample_data('doctor', **kwargs),
        'deceptive_opinion_spam': lambda: load_deceptive_opinion_spam(**kwargs),
        'yelp': lambda: load_yelp_dataset(**kwargs),
    }
    
    if name not in loaders:
        raise ValueError(f"Unknown dataset: {name}. Available: {list(loaders.keys())}")
    
    return loaders[name]()
