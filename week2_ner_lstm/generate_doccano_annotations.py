"""
WEEK 2 - PART 1: PREPARE DOCCANO-STYLE ANNOTATIONS
Convert training data to Doccano JSONL format for proper annotation
"""

import os
import json
from pathlib import Path

class DoccanoAnnotationGenerator:
    """
    Generate annotations in Doccano format
    Doccano format: {"text": "...", "entities": [[start, end, "LABEL"]]}
    """
    
    def __init__(self, text_dir="data/extracted_text", output_dir="data/doccano_annotations"):
        self.text_dir = text_dir
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)
        
        # Load metadata for ground truth
        self.load_metadata()
    
    def load_metadata(self):
        """Load contract metadata for entity extraction"""
        metadata_file = "data/sample_pdfs/contracts_metadata.json"
        
        if os.path.exists(metadata_file):
            with open(metadata_file, 'r') as f:
                self.contracts = json.load(f)
            print(f"Loaded metadata for {len(self.contracts)} contracts")
        else:
            self.contracts = []
            print("Warning: No metadata found")
    
    def find_entity_positions(self, text, entity_text):
        """Find all positions of entity in text"""
        positions = []
        start = 0
        while True:
            pos = text.find(entity_text, start)
            if pos == -1:
                break
            positions.append((pos, pos + len(entity_text)))
            start = pos + 1
        return positions
    
    def extract_entities_from_contract(self, text, contract_info):
        """
        Extract entities from contract text using metadata
        Returns list of [start, end, label] tuples
        """
        entities = []
        
        # Extract DATES
        dates = [
            contract_info['effective_date'],
            contract_info['termination_date']
        ]
        for date in dates:
            positions = self.find_entity_positions(text, date)
            for start, end in positions:
                entities.append([start, end, "DATE"])
        
        # Extract MONEY
        money = contract_info['payment_amount']
        positions = self.find_entity_positions(text, money)
        for start, end in positions:
            entities.append([start, end, "MONEY"])
        
        # Extract ORG (Organizations)
        orgs = [contract_info['party_a'], contract_info['party_b']]
        for org in orgs:
            positions = self.find_entity_positions(text, org)
            for start, end in positions:
                entities.append([start, end, "ORG"])
        
        # Extract PERSON
        persons = [contract_info['rep_a'], contract_info['rep_b']]
        for person in persons:
            positions = self.find_entity_positions(text, person)
            for start, end in positions:
                entities.append([start, end, "PERSON"])
        
        # Extract TERMINATION clause
        termination = contract_info['termination_clause']
        positions = self.find_entity_positions(text, termination)
        for start, end in positions:
            entities.append([start, end, "TERMINATION"])
        
        # Remove duplicates and sort
        entities = sorted(list(set(map(tuple, entities))), key=lambda x: x[0])
        entities = [list(e) for e in entities]
        
        return entities
    
    def generate_doccano_jsonl(self):
        """
        Generate Doccano JSONL format annotations
        Format: One JSON object per line
        {"text": "...", "entities": [[start, end, "LABEL"], ...]}
        """
        text_files = sorted(Path(self.text_dir).glob("contract_*.txt"))
        
        output_file = os.path.join(self.output_dir, "annotated_contracts.jsonl")
        
        print(f"\nGenerating Doccano annotations for {len(text_files)} contracts...")
        print("="*60)
        
        annotations = []
        entity_counts = {"DATE": 0, "MONEY": 0, "ORG": 0, "PERSON": 0, "TERMINATION": 0}
        
        with open(output_file, 'w', encoding='utf-8') as f:
            for i, text_file in enumerate(text_files):
                # Read text
                with open(text_file, 'r', encoding='utf-8') as tf:
                    text = tf.read()
                
                # Get corresponding metadata
                contract_num = int(text_file.stem.split('_')[1])
                contract_info = self.contracts[contract_num - 1]
                
                # Extract entities
                entities = self.extract_entities_from_contract(text, contract_info)
                
                # Count entities
                for entity in entities:
                    entity_counts[entity[2]] += 1
                
                # Create Doccano format
                doccano_format = {
                    "text": text,
                    "entities": entities,
                    "metadata": {
                        "contract_id": contract_num,
                        "filename": text_file.name
                    }
                }
                
                # Write as JSONL (one JSON per line)
                f.write(json.dumps(doccano_format, ensure_ascii=False) + '\n')
                annotations.append(doccano_format)
                
                if (i + 1) % 20 == 0:
                    print(f"Annotated {i+1}/{len(text_files)} contracts...")
        
        print("\n" + "="*60)
        print("✓ Doccano annotations generated!")
        print(f"✓ Total contracts: {len(annotations)}")
        print(f"✓ Saved to: {output_file}")
        print(f"✓ Format: Doccano JSONL (industry standard)")
        
        print("\nEntity counts:")
        total_entities = 0
        for entity_type, count in entity_counts.items():
            print(f"  • {entity_type}: {count}")
            total_entities += count
        
        print(f"\n✓ Total entities annotated: {total_entities}")
        
        # Also save summary
        summary = {
            "total_documents": len(annotations),
            "total_entities": total_entities,
            "entity_counts": entity_counts,
            "format": "Doccano JSONL",
            "entity_labels": ["DATE", "MONEY", "ORG", "PERSON", "TERMINATION"]
        }
        
        summary_file = os.path.join(self.output_dir, "annotation_summary.json")
        with open(summary_file, 'w') as f:
            json.dump(summary, f, indent=2)
        
        print(f"✓ Summary saved to: {summary_file}")
        
        return annotations

def main():
    """Main execution"""
    
    print("="*60)
    print("WEEK 2 - DOCCANO ANNOTATION GENERATION")
    print("="*60)
    print("\nDoccano is the industry-standard annotation tool for NER.")
    print("We're generating annotations in Doccano JSONL format.")
    
    generator = DoccanoAnnotationGenerator()
    annotations = generator.generate_doccano_jsonl()
    
    # Show sample annotation
    print("\n" + "="*60)
    print("SAMPLE DOCCANO ANNOTATION:")
    print("="*60)
    
    sample = annotations[0]
    print(f"\nText (first 200 chars):")
    print(sample['text'][:200] + "...")
    
    print(f"\nEntities (first 5):")
    for entity in sample['entities'][:5]:
        start, end, label = entity
        entity_text = sample['text'][start:end]
        print(f"  [{start:4d}, {end:4d}] {label:12s} → '{entity_text}'")
    
    print("\n" + "="*60)
    print("DOCCANO ANNOTATIONS COMPLETE! ✓")
    print("="*60)
    print("\nThis format can be:")
    print("  • Imported into Doccano tool for visualization")
    print("  • Used for LSTM training")
    print("  • Shared with annotation teams")
    print("  • Industry-standard format")

if __name__ == "__main__":
    main()