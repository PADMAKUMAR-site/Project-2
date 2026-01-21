"""
WEEK 2 - PART 2: TRAIN NER MODEL
Train custom NER model to extract legal entities
Using Spacy for faster training (alternative to Bi-LSTM)
"""

import os
import json
import random
import spacy
from spacy.training import Example
from spacy.util import minibatch, compounding
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

class LegalNERTrainer:
    """
    Train custom NER model for legal documents
    """
    
    def __init__(self, training_data_file="data/ner_training/training_data.json"):
        """Initialize trainer"""
        self.training_data_file = training_data_file
        self.model_dir = "models/ner_model"
        os.makedirs(self.model_dir, exist_ok=True)
        
        # Entity labels
        self.labels = ["DATE", "MONEY", "ORG", "PERSON", "TERMINATION"]
    
    def load_training_data(self):
        """
        Load and format training data for Spacy
        """
        with open(self.training_data_file, 'r') as f:
            raw_data = json.load(f)
        
        # Convert to Spacy format: (text, {"entities": [(start, end, label)]})
        spacy_format = []
        
        for item in raw_data:
            text = item['text']
            entities = [(e['start'], e['end'], e['label']) for e in item['entities']]
            spacy_format.append((text, {"entities": entities}))
        
        print(f"Loaded {len(spacy_format)} training examples")
        return spacy_format
    
    def create_model(self):
        """
        Create blank Spacy NER model
        """
        # Create blank English model
        nlp = spacy.blank("en")
        
        # Add NER pipeline
        if "ner" not in nlp.pipe_names:
            ner = nlp.add_pipe("ner")
        else:
            ner = nlp.get_pipe("ner")
        
        # Add labels
        for label in self.labels:
            ner.add_label(label)
        
        return nlp
    
    def train_model(self, n_iter=30):
        """
        Train the NER model
        """
        print("\n" + "="*60)
        print("TRAINING NER MODEL")
        print("="*60)
        
        # Load data
        training_data = self.load_training_data()
        
        # Create model
        nlp = self.create_model()
        
        # Get NER component
        ner = nlp.get_pipe("ner")
        
        # Initialize optimizer
        optimizer = nlp.begin_training()
        
        # Training loop
        print(f"\nTraining for {n_iter} iterations...")
        
        for iteration in range(n_iter):
            random.shuffle(training_data)
            losses = {}
            
            # Batch training
            batches = minibatch(training_data, size=compounding(4.0, 32.0, 1.001))
            
            for batch in batches:
                examples = []
                for text, annotations in batch:
                    doc = nlp.make_doc(text)
                    example = Example.from_dict(doc, annotations)
                    examples.append(example)
                
                nlp.update(examples, drop=0.3, sgd=optimizer, losses=losses)
            
            if (iteration + 1) % 5 == 0:
                print(f"  Iteration {iteration+1}/{n_iter} - Loss: {losses.get('ner', 0):.2f}")
        
        print("\n✓ Training complete!")
        
        # Save model
        nlp.to_disk(self.model_dir)
        print(f"✓ Model saved to: {self.model_dir}")
        
        return nlp
    
    def test_model(self, nlp):
        """
        Test model on sample text
        """
        print("\n" + "="*60)
        print("TESTING MODEL")
        print("="*60)
        
        # Test samples
        test_texts = [
            "This Agreement is entered into on 2024-01-15 between Microsoft Corporation and Apple Inc.",
            "Party A shall pay Party B a total fee of $500,000 for services rendered.",
            "Either party may terminate this agreement with 30 days written notice.",
            "The contract was signed by John Smith on 2023-06-20 for Google LLC."
        ]
        
        print("\nTest predictions:\n")
        
        for text in test_texts:
            doc = nlp(text)
            print(f"Text: {text}")
            print(f"Entities found:")
            
            if doc.ents:
                for ent in doc.ents:
                    print(f"  • {ent.text:30s} → {ent.label_}")
            else:
                print("  (No entities found)")
            print()
        
        return True
    
    def evaluate_model(self, nlp, test_size=20):
        """
        Evaluate model performance
        """
        print("\n" + "="*60)
        print("EVALUATING MODEL")
        print("="*60)
        
        # Load test data (last 20 documents)
        with open(self.training_data_file, 'r') as f:
            all_data = json.load(f)
        
        test_data = all_data[-test_size:]
        
        # Calculate metrics
        true_positives = {label: 0 for label in self.labels}
        false_positives = {label: 0 for label in self.labels}
        false_negatives = {label: 0 for label in self.labels}
        
        for item in test_data:
            text = item['text']
            true_entities = set((e['text'], e['label']) for e in item['entities'])
            
            doc = nlp(text)
            predicted_entities = set((ent.text, ent.label_) for ent in doc.ents)
            
            for label in self.labels:
                true_label_ents = {e for e in true_entities if e[1] == label}
                pred_label_ents = {e for e in predicted_entities if e[1] == label}
                
                true_positives[label] += len(true_label_ents & pred_label_ents)
                false_positives[label] += len(pred_label_ents - true_label_ents)
                false_negatives[label] += len(true_label_ents - pred_label_ents)
        
        # Calculate F1 scores
        print("\nPerformance Metrics:\n")
        print(f"{'Entity Type':<15} {'Precision':<12} {'Recall':<12} {'F1-Score':<12}")
        print("-" * 55)
        
        overall_f1 = []
        
        for label in self.labels:
            tp = true_positives[label]
            fp = false_positives[label]
            fn = false_negatives[label]
            
            precision = tp / (tp + fp) if (tp + fp) > 0 else 0
            recall = tp / (tp + fn) if (tp + fn) > 0 else 0
            f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
            
            overall_f1.append(f1)
            
            print(f"{label:<15} {precision:<12.2%} {recall:<12.2%} {f1:<12.2%}")
        
        avg_f1 = sum(overall_f1) / len(overall_f1)
        print("-" * 55)
        print(f"{'AVERAGE':<15} {'':<12} {'':<12} {avg_f1:<12.2%}")
        
        # Save metrics
        metrics = {
            "precision": {label: true_positives[label] / (true_positives[label] + false_positives[label]) 
                         if (true_positives[label] + false_positives[label]) > 0 else 0 
                         for label in self.labels},
            "recall": {label: true_positives[label] / (true_positives[label] + false_negatives[label]) 
                      if (true_positives[label] + false_negatives[label]) > 0 else 0 
                      for label in self.labels},
            "f1_score": avg_f1
        }
        
        metrics_file = os.path.join(self.model_dir, "metrics.json")
        with open(metrics_file, 'w') as f:
            json.dump(metrics, f, indent=2)
        
        print(f"\n✓ Metrics saved to: {metrics_file}")
        
        return metrics

def main():
    """Main execution for Week 2 training"""
    
    print("="*60)
    print("WEEK 2: TRAIN CUSTOM NER MODEL FOR LEGAL DOCUMENTS")
    print("="*60)
    
    # Initialize trainer
    trainer = LegalNERTrainer()
    
    # Train model
    nlp = trainer.train_model(n_iter=30)
    
    # Test model
    trainer.test_model(nlp)
    
    # Evaluate model
    metrics = trainer.evaluate_model(nlp)
    
    print("\n" + "="*60)
    print("WEEK 2 COMPLETE! ✓")
    print("="*60)
    print(f"\nF1-Score: {metrics['f1_score']:.2%}")
    print("\nModel saved and ready to use!")
    print("Next step: Week 3 - Add validation rules")

if __name__ == "__main__":
    main()
