"""
WEEK 2 - PART 1: PREPARE TRAINING DATA FOR NER
Automatically annotate extracted text with entity labels
"""

import os
import json
import re
from pathlib import Path

class NERDataPreparator:
    """
    Prepare training data for NER model
    Automatically annotate entities in extracted text
    """
    
    def __init__(self, text_dir="data/extracted_text", output_dir="data/ner_training"):
        """Initialize data preparator"""
        self.text_dir = text_dir
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)
        
        # Entity types
        self.entity_types = {
            "DATE": r'\d{4}-\d{2}-\d{2}',
            "MONEY": r'\$[\d,]+',
            "ORG": None,  # Will use company list
            "PERSON": None,  # Will use person list
            "TERMINATION": None  # Will detect termination clauses
        }
        
        # Load known organizations and persons from metadata
        self.load_known_entities()
    
    def load_known_entities(self):
        """Load known companies and persons from contract metadata"""
        metadata_file = "sample_pdfs/contracts_metadata.json"
        
        if os.path.exists(metadata_file):
            with open(metadata_file, 'r') as f:
                contracts = json.load(f)
            
            # Extract unique organizations and persons
            self.organizations = set()
            self.persons = set()
            
            for contract in contracts:
                self.organizations.add(contract['party_a'])
                self.organizations.add(contract['party_b'])
                self.persons.add(contract['rep_a'])
                self.persons.add(contract['rep_b'])
            
            print(f"Loaded {len(self.organizations)} organizations and {len(self.persons)} persons")
    
    def find_entities(self, text):
        """
        Find all entities in text
        Returns list of (entity_text, entity_type, start, end)
        """
        entities = []
        
        # Find DATEs
        for match in re.finditer(self.entity_types['DATE'], text):
            entities.append({
                "text": match.group(),
                "label": "DATE",
                "start": match.start(),
                "end": match.end()
            })
        
        # Find MONEY
        for match in re.finditer(self.entity_types['MONEY'], text):
            entities.append({
                "text": match.group(),
                "label": "MONEY",
                "start": match.start(),
                "end": match.end()
            })
        
        # Find ORGanizations
        for org in self.organizations:
            for match in re.finditer(re.escape(org), text):
                entities.append({
                    "text": match.group(),
                    "label": "ORG",
                    "start": match.start(),
                    "end": match.end()
                })
        
        # Find PERSONs
        for person in self.persons:
            for match in re.finditer(re.escape(person), text):
                entities.append({
                    "text": match.group(),
                    "label": "PERSON",
                    "start": match.start(),
                    "end": match.end()
                })
        
        # Find TERMINATION clauses
        termination_pattern = r'(Either party.*?written notice|This agreement may be terminated.*?notice|Termination clause.*?notice)'
        for match in re.finditer(termination_pattern, text, re.IGNORECASE):
            entities.append({
                "text": match.group(),
                "label": "TERMINATION",
                "start": match.start(),
                "end": match.end()
            })
        
        # Sort by start position
        entities.sort(key=lambda x: x['start'])
        
        return entities
    
    def convert_to_bio_format(self, text, entities):
        """
        Convert text and entities to BIO format for NER training
        B-TYPE: Beginning of entity
        I-TYPE: Inside entity
        O: Outside entity
        """
        tokens = text.split()
        labels = ['O'] * len(tokens)
        
        # Track character positions
        char_pos = 0
        token_positions = []
        for token in tokens:
            start = text.find(token, char_pos)
            end = start + len(token)
            token_positions.append((start, end))
            char_pos = end
        
        # Assign labels based on entities
        for entity in entities:
            entity_start = entity['start']
            entity_end = entity['end']
            entity_label = entity['label']
            
            for i, (token_start, token_end) in enumerate(token_positions):
                # Check if token is part of entity
                if token_start >= entity_start and token_end <= entity_end:
                    if token_start == entity_start or labels[i] == 'O':
                        labels[i] = f'B-{entity_label}'
                    else:
                        labels[i] = f'I-{entity_label}'
        
        return list(zip(tokens, labels))
    
    def prepare_training_data(self):
        """
        Prepare all training data from extracted text
        """
        text_files = list(Path(self.text_dir).glob("*.txt"))
        
        if "processing_summary" in str(text_files[0]):
            text_files = [f for f in text_files if "processing_summary" not in str(f)]
        
        print(f"\nPreparing training data from {len(text_files)} documents...")
        print("="*60)
        
        all_training_data = []
        entity_counts = {
            "DATE": 0,
            "MONEY": 0,
            "ORG": 0,
            "PERSON": 0,
            "TERMINATION": 0
        }
        
        for i, text_file in enumerate(text_files, 1):
            with open(text_file, 'r', encoding='utf-8') as f:
                text = f.read()
            
            # Find entities
            entities = self.find_entities(text)
            
            # Convert to BIO format
            bio_data = self.convert_to_bio_format(text, entities)
            
            all_training_data.append({
                "filename": text_file.name,
                "text": text,
                "entities": entities,
                "bio_format": bio_data
            })
            
            # Count entities
            for entity in entities:
                entity_counts[entity['label']] += 1
            
            if i % 20 == 0:
                print(f"Processed {i}/{len(text_files)} documents...")
        
        # Save training data
        output_file = os.path.join(self.output_dir, "training_data.json")
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(all_training_data, f, indent=2)
        
        print("\n" + "="*60)
        print("✓ Training data prepared!")
        print(f"✓ Total documents: {len(all_training_data)}")
        print(f"✓ Saved to: {output_file}")
        
        print("\nEntity counts:")
        for entity_type, count in entity_counts.items():
            print(f"  • {entity_type}: {count}")
        
        return all_training_data, entity_counts

def main():
    """Main execution for data preparation"""
    
    print("="*60)
    print("WEEK 2 - PART 1: PREPARING NER TRAINING DATA")
    print("="*60)
    
    preparator = NERDataPreparator()
    training_data, entity_counts = preparator.prepare_training_data()
    
    # Show sample
    print("\n" + "="*60)
    print("SAMPLE ANNOTATED DATA (First 10 tokens):")
    print("="*60)
    
    sample = training_data[0]['bio_format'][:10]
    for token, label in sample:
        print(f"{token:30s} {label}")
    
    print("\n" + "="*60)
    print("DATA PREPARATION COMPLETE! ✓")
    print("="*60)
    print("\nNext: Train NER model on this annotated data")

if __name__ == "__main__":
    main()
