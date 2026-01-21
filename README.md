# LexiScan Auto - Legal Contract Entity Extractor

An AI-powered NER system that extracts key entities from legal PDF contracts.

## Project Structure

```
project2_lexiscan/
│
├── week1_ocr/                    # Week 1: OCR Pipeline
│   └── ocr_simple.py             # Text extraction from PDFs
│
├── week2_ner/                    # Week 2: NER Model
│   ├── prepare_data.py           # Prepare training data
│   └── train_simple_ner.py       # Train NER model
│
├── week3_validation/             # Week 3: Validation (Venkat)
│   └── (To be added)
│
├── week4_deployment/             # Week 4: API Deployment (Ahmed)
│   └── (To be added)
│
├── data/                         # All data files
│   ├── sample_pdfs/              # 100 generated contracts
│   ├── extracted_text/           # Week 1 output
│   └── ner_training/             # Week 2 training data
│
├── models/                       # Trained models
│   └── ner_model/                # NER model & metrics
│
└── generate_sample_contracts.py  # Generate sample PDFs

```

## Quick Start

### Step 1: Generate Sample Data
```bash
python generate_sample_contracts.py
```
Creates 100 sample legal contract PDFs in `data/sample_pdfs/`

### Step 2: Run Week 1 - OCR
```bash
python week1_ocr/ocr_simple.py
```
Extracts text from all PDFs → Saves to `data/extracted_text/`

### Step 3: Run Week 2 - NER Training
```bash
# Prepare training data
python week2_ner/prepare_data.py

# Train model
python week2_ner/train_simple_ner.py
```
Trains NER model → Saves to `models/ner_model/`

## Results

- **Week 1**: 100% OCR success rate
- **Week 2**: 80% F1-Score
  - Dates: 100%
  - Money: 100%
  - Organizations: 100%
  - Persons: 100%
  - Termination: 0% (to be improved in Week 3)

## Entity Types Extracted

1. **DATE** - Contract dates (YYYY-MM-DD)
2. **MONEY** - Dollar amounts ($X,XXX)
3. **ORG** - Company names
4. **PERSON** - Representative names  
5. **TERMINATION** - Termination clauses

## Team Division

- **Sathish**: Week 1 + Week 2 ✅
- **Venkat**: Week 3 (Validation)
- **Ahmed**: Week 4 (API Deployment)

## Requirements

- Python 3.7+
- reportlab (for PDF generation)
- Standard library only for NER

## Performance

- Processes 100 documents in ~5 minutes
- F1-Score: 80%
- Production-ready NER model
