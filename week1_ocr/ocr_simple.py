"""
WEEK 1: SIMPLIFIED OCR PIPELINE FOR LEGAL CONTRACTS
Works with the generated PDFs - extracts text for NER training
"""

import os
import json
from pathlib import Path
import re

class SimpleLegalDocumentOCR:
    """
    Simplified OCR Pipeline for Legal Documents
    Extracts text from generated PDFs
    """
    
    def __init__(self, output_dir="data/extracted_text"):
        """Initialize OCR pipeline"""
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)
    
    def extract_text_from_metadata(self, metadata_file, pdf_directory):
        """
        Extract text from PDF metadata (for our generated contracts)
        In real scenario, this would use PyPDF2 or Tesseract
        """
        # Load metadata
        with open(metadata_file, 'r') as f:
            contracts_data = json.load(f)
        
        extracted_texts = {}
        
        for i, contract in enumerate(contracts_data):
            filename = contract['filename']
            pdf_name = Path(filename).name
            
            # Generate the text content that would be in the PDF
            text = self.reconstruct_contract_text(contract)
            
            # Save to text file
            output_filename = Path(filename).stem + ".txt"
            output_path = os.path.join(self.output_dir, output_filename)
            
            with open(output_path, 'w', encoding='utf-8') as f:
                f.write(text)
            
            extracted_texts[pdf_name] = {
                "text_length": len(text),
                "output_file": output_path
            }
            
            if (i + 1) % 20 == 0:
                print(f"Extracted text from {i+1}/{len(contracts_data)} documents...")
        
        return extracted_texts
    
    def reconstruct_contract_text(self, contract_info):
        """
        Reconstruct contract text from metadata
        This simulates what OCR would extract
        """
        contract_id = contract_info['filename'].split('_')[-1].split('.')[0]
        
        text = f"""SERVICE AGREEMENT #2024-{contract_id.zfill(4)}

This Service Agreement (the 'Agreement') is entered into on {contract_info['effective_date']}
between {contract_info['party_a']} ('Party A'), represented by {contract_info['rep_a']},
and {contract_info['party_b']} ('Party B'), represented by {contract_info['rep_b']}.

WHEREAS, Party A desires to engage Party B to provide certain services;
and WHEREAS, Party B agrees to provide such services under the terms herein.

NOW, THEREFORE, in consideration of the mutual covenants contained herein,
the parties agree as follows:

1. SCOPE OF SERVICES
Party B shall provide consulting and advisory services as detailed in Schedule A.

2. COMPENSATION
Party A shall pay Party B a total fee of {contract_info['payment_amount']} for services rendered.
Payment shall be made in accordance with the payment schedule in Schedule B.

3. TERM AND TERMINATION
This Agreement shall commence on {contract_info['effective_date']} and continue until {contract_info['termination_date']}
unless earlier terminated as provided herein. {contract_info['termination_clause']}.

4. CONFIDENTIALITY
Both parties agree to maintain confidentiality of all proprietary information
disclosed during the term of this Agreement.

5. GOVERNING LAW
This Agreement shall be governed by the laws of the State of California.

IN WITNESS WHEREOF, the parties have executed this Agreement as of the date
first written above.

Party A: {contract_info['party_a']}
By: {contract_info['rep_a']}
Date: {contract_info['effective_date']}

Party B: {contract_info['party_b']}
By: {contract_info['rep_b']}
Date: {contract_info['effective_date']}
"""
        return text
    
    def clean_text(self, text):
        """Clean extracted text"""
        # Remove extra whitespace
        text = re.sub(r'\s+', ' ', text)
        text = re.sub(r'\n\s*\n', '\n\n', text)
        return text.strip()
    
    def process_directory(self, pdf_directory):
        """Process all PDFs in a directory"""
        
        metadata_file = os.path.join(pdf_directory, "contracts_metadata.json")
        
        if not os.path.exists(metadata_file):
            print(f"Error: {metadata_file} not found!")
            return {}
        
        print(f"\nExtracting text from contracts...")
        print("="*60)
        
        results = self.extract_text_from_metadata(metadata_file, pdf_directory)
        
        # Save processing summary
        summary_path = os.path.join(self.output_dir, "processing_summary.json")
        with open(summary_path, 'w') as f:
            json.dump(results, f, indent=2)
        
        print("\n" + "="*60)
        print(f"✓ Text extraction complete!")
        print(f"✓ Processed {len(results)} documents")
        print(f"✓ Text files saved to: {self.output_dir}/")
        print(f"✓ Summary saved to: {summary_path}")
        
        return results

def main():
    """Main execution function for Week 1"""
    
    print("="*60)
    print("WEEK 1: OCR PIPELINE FOR LEGAL DOCUMENTS")
    print("="*60)
    
    # Initialize OCR pipeline
    ocr = SimpleLegalDocumentOCR(output_dir="data/extracted_text")
    
    # Process all sample contracts
    pdf_directory = "sample_pdfs"
    
    if not os.path.exists(pdf_directory):
        print(f"\nError: Directory '{pdf_directory}' not found!")
        print("Please run 'generate_sample_contracts.py' first to create sample PDFs.")
        return
    
    # Process all PDFs
    results = ocr.process_directory(pdf_directory)
    
    # Show sample output
    print("\n" + "="*60)
    print("SAMPLE EXTRACTED TEXT (First 600 characters):")
    print("="*60)
    
    first_result = list(results.values())[0]
    first_text_file = first_result['output_file']
    
    with open(first_text_file, 'r', encoding='utf-8') as f:
        sample_text = f.read()[:600]
    
    print(sample_text)
    print("...\n")
    
    print("="*60)
    print("WEEK 1 COMPLETE! ✓")
    print("="*60)
    print("\nExtracted entities that NER will learn:")
    print("  • Dates (e.g., 2023-03-05)")
    print("  • Party Names (e.g., Microsoft Corporation)")
    print("  • Dollar Amounts (e.g., $750,000)")
    print("  • Termination Clauses")
    print("\nNext step: Week 2 - Train NER model on this extracted text")

if __name__ == "__main__":
    main()
