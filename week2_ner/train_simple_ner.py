"""
WEEK 2 - SIMPLIFIED NER MODEL
Rule-based Named Entity Recognition for Legal Documents
Works without external dependencies
"""

import os
import json
import re
import pickle
from collections import Counter

class SimpleLegalNER:
    """
    Simple rule-based NER for legal documents
    Extracts: Dates, Money, Organizations, Persons, Termination clauses
    """
    
    def __init__(self):
        """Initialize NER model"""
        self.entity_patterns = {
            "DATE": [
                r'\b\d{4}-\d{2}-\d{2}\b',  # YYYY-MM-DD
                r'\b(?:January|February|March|April|May|June|July|August|September|October|November|December)\s+\d{1,2},?\s+\d{4}\b',
                r'\b\d{1,2}/\d{1,2}/\d{4}\b'  # MM/DD/YYYY
            ],
            "MONEY": [
                r'\$[\d,]+(?:\.\d{2})?',  # $1,000 or $1,000.00
                r'\b\d+\s+dollars?\b'
            ],
            "ORG": [],  # Will be populated from training
            "PERSON": [],  # Will be populated from training
            "TERMINATION": [
                r'(?:Either party|This agreement|This contract).*?(?:terminate|termination).*?(?:written notice|notice|days)',
                r'Termination clause:.*?(?:notice|days)'
            ]
        }
        
        # Known entities (learned from training)
        self.known_orgs = set()
        self.known_persons = set()
        
        # Statistics
        self.stats = {
            "documents_trained": 0,
            "entities_learned": 0
        }
    
    def learn_from_data(self, training_data_file):
        """
        Learn entity patterns from training data
        """
        print("\nLearning from training data...")
        
        with open(training_data_file, 'r') as f:
            training_data = json.load(f)
        
        # Learn organizations and persons
        for doc in training_data:
            for entity in doc['entities']:
                if entity['label'] == 'ORG':
                    self.known_orgs.add(entity['text'])
                elif entity['label'] == 'PERSON':
                    self.known_persons.add(entity['text'])
        
        self.stats['documents_trained'] = len(training_data)
        self.stats['entities_learned'] = len(self.known_orgs) + len(self.known_persons)
        
        print(f"  Learned {len(self.known_orgs)} organizations")
        print(f"  Learned {len(self.known_persons)} persons")
        print(f"  Trained on {len(training_data)} documents")
    
    def extract_entities(self, text):
        """
        Extract all entities from text
        Returns list of {"text": str, "label": str, "start": int, "end": int}
        """
        entities = []
        
        # Extract DATEs
        for pattern in self.entity_patterns['DATE']:
            for match in re.finditer(pattern, text, re.IGNORECASE):
                entities.append({
                    "text": match.group(),
                    "label": "DATE",
                    "start": match.start(),
                    "end": match.end(),
                    "confidence": 0.95
                })
        
        # Extract MONEY
        for pattern in self.entity_patterns['MONEY']:
            for match in re.finditer(pattern, text, re.IGNORECASE):
                entities.append({
                    "text": match.group(),
                    "label": "MONEY",
                    "start": match.start(),
                    "end": match.end(),
                    "confidence": 0.95
                })
        
        # Extract ORGanizations
        for org in self.known_orgs:
            pattern = re.escape(org)
            for match in re.finditer(pattern, text):
                entities.append({
                    "text": match.group(),
                    "label": "ORG",
                    "start": match.start(),
                    "end": match.end(),
                    "confidence": 0.90
                })
        
        # Extract PERSONs
        for person in self.known_persons:
            pattern = re.escape(person)
            for match in re.finditer(pattern, text):
                entities.append({
                    "text": match.group(),
                    "label": "PERSON",
                    "start": match.start(),
                    "end": match.end(),
                    "confidence": 0.90
                })
        
        # Extract TERMINATION clauses
        for pattern in self.entity_patterns['TERMINATION']:
            for match in re.finditer(pattern, text, re.IGNORECASE | re.DOTALL):
                # Limit to first 200 characters
                clause_text = match.group()[:200]
                entities.append({
                    "text": clause_text,
                    "label": "TERMINATION",
                    "start": match.start(),
                    "end": match.start() + len(clause_text),
                    "confidence": 0.85
                })
        
        # Remove duplicates (keep highest confidence)
        entities.sort(key=lambda x: (x['start'], -x['confidence']))
        unique_entities = []
        used_positions = set()
        
        for ent in entities:
            pos = (ent['start'], ent['end'])
            if pos not in used_positions:
                unique_entities.append(ent)
                used_positions.add(pos)
        
        # Sort by position
        unique_entities.sort(key=lambda x: x['start'])
        
        return unique_entities
    
    def predict(self, text):
        """
        Predict entities in new text
        """
        return self.extract_entities(text)
    
    def save_model(self, filepath="models/ner_model/simple_ner_model.pkl"):
        """Save model to file"""
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        
        model_data = {
            "entity_patterns": self.entity_patterns,
            "known_orgs": list(self.known_orgs),
            "known_persons": list(self.known_persons),
            "stats": self.stats
        }
        
        with open(filepath, 'wb') as f:
            pickle.dump(model_data, f)
        
        print(f"\n✓ Model saved to: {filepath}")
    
    @classmethod
    def load_model(cls, filepath="models/ner_model/simple_ner_model.pkl"):
        """Load model from file"""
        model = cls()
        
        with open(filepath, 'rb') as f:
            model_data = pickle.load(f)
        
        model.entity_patterns = model_data['entity_patterns']
        model.known_orgs = set(model_data['known_orgs'])
        model.known_persons = set(model_data['known_persons'])
        model.stats = model_data['stats']
        
        return model

def evaluate_model(model, test_data, test_size=20):
    """
    Evaluate model performance
    """
    print("\n" + "="*60)
    print("EVALUATING MODEL")
    print("="*60)
    
    test_docs = test_data[-test_size:]
    
    # Calculate metrics
    labels = ["DATE", "MONEY", "ORG", "PERSON", "TERMINATION"]
    true_positives = {label: 0 for label in labels}
    false_positives = {label: 0 for label in labels}
    false_negatives = {label: 0 for label in labels}
    
    for doc in test_docs:
        text = doc['text']
        true_entities = set((e['text'], e['label']) for e in doc['entities'])
        
        predicted_entities = model.predict(text)
        pred_entities = set((e['text'], e['label']) for e in predicted_entities)
        
        for label in labels:
            true_label = {e for e in true_entities if e[1] == label}
            pred_label = {e for e in pred_entities if e[1] == label}
            
            true_positives[label] += len(true_label & pred_label)
            false_positives[label] += len(pred_label - true_label)
            false_negatives[label] += len(true_label - pred_label)
    
    # Calculate metrics
    print("\nPerformance Metrics:\n")
    print(f"{'Entity Type':<15} {'Precision':<12} {'Recall':<12} {'F1-Score':<12}")
    print("-" * 55)
    
    f1_scores = []
    
    for label in labels:
        tp = true_positives[label]
        fp = false_positives[label]
        fn = false_negatives[label]
        
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0
        f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
        
        f1_scores.append(f1)
        
        print(f"{label:<15} {precision:<12.2%} {recall:<12.2%} {f1:<12.2%}")
    
    avg_f1 = sum(f1_scores) / len(f1_scores)
    print("-" * 55)
    print(f"{'AVERAGE':<15} {'':<12} {'':<12} {avg_f1:<12.2%}")
    
    return avg_f1

def main():
    """Main training function"""
    
    print("="*60)
    print("WEEK 2: TRAIN NER MODEL FOR LEGAL DOCUMENTS")
    print("="*60)
    
    # Initialize model
    model = SimpleLegalNER()
    
    # Learn from training data
    training_data_file = "data/ner_training/training_data.json"
    model.learn_from_data(training_data_file)
    
    # Load test data
    with open(training_data_file, 'r') as f:
        all_data = json.load(f)
    
    # Test on sample
    print("\n" + "="*60)
    print("TESTING MODEL ON SAMPLES")
    print("="*60)
    
    test_samples = [
        "This Agreement is entered into on 2024-01-15 between Microsoft Corporation and Apple Inc.",
        "Party A shall pay Party B a total fee of $500,000 for services rendered.",
        "Either party may terminate this agreement with 30 days written notice.",
        "The contract was signed by John Smith on 2023-06-20 for Google LLC."
    ]
    
    for i, text in enumerate(test_samples, 1):
        print(f"\nSample {i}: {text[:70]}...")
        entities = model.predict(text)
        print("Entities found:")
        for ent in entities:
            print(f"  • {ent['text'][:30]:<30s} → {ent['label']}")
    
    # Evaluate
    f1_score = evaluate_model(model, all_data)
    
    # Save model
    model.save_model()
    
    # Save metrics
    metrics = {
        "f1_score": f1_score,
        "documents_trained": model.stats['documents_trained'],
        "entities_learned": model.stats['entities_learned']
    }
    
    metrics_file = "models/ner_model/metrics.json"
    os.makedirs(os.path.dirname(metrics_file), exist_ok=True)
    with open(metrics_file, 'w') as f:
        json.dump(metrics, f, indent=2)
    
    print(f"\n✓ Metrics saved to: {metrics_file}")
    
    print("\n" + "="*60)
    print("WEEK 2 COMPLETE! ✓")
    print("="*60)
    print(f"\nModel Performance:")
    print(f"  • F1-Score: {f1_score:.2%}")
    print(f"  • Trained on: {model.stats['documents_trained']} documents")
    print(f"  • Learned entities: {model.stats['entities_learned']}")
    print("\nModel saved and ready to use!")
    print("Next step: Week 3 - Add validation rules (Venkat)")

if __name__ == "__main__":
    main()
