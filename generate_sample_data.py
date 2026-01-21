"""
Sample Legal Contract Generator
Creates realistic legal contracts for training NER model
"""

import random
from datetime import datetime, timedelta
from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas
from reportlab.lib.units import inch
import os

# Sample data for generating contracts
PARTIES = [
    "Microsoft Corporation",
    "Apple Inc.",
    "Google LLC",
    "Amazon.com Inc.",
    "Tesla Motors Inc.",
    "Meta Platforms Inc.",
    "Netflix Inc.",
    "Adobe Systems",
    "Oracle Corporation",
    "IBM Corporation",
    "Salesforce Inc.",
    "Intel Corporation",
    "NVIDIA Corporation",
    "Cisco Systems Inc.",
    "PayPal Holdings Inc."
]

PARTY_REPRESENTATIVES = [
    "John Smith", "Sarah Johnson", "Michael Chen", "Emily Davis",
    "David Wilson", "Jennifer Martinez", "Robert Anderson", "Lisa Taylor",
    "James Brown", "Maria Garcia", "William Jones", "Jessica Miller",
    "Thomas Lee", "Amanda White", "Christopher Harris", "Michelle Robinson"
]

TERMINATION_CLAUSES = [
    "Either party may terminate this agreement with 30 days written notice",
    "This agreement may be terminated by either party with 60 days prior written notice",
    "Termination clause: Either party may terminate upon 90 days written notice",
    "This contract may be terminated with 45 days notice to the other party",
    "Either party has the right to terminate with 30 days advance written notice"
]

def generate_random_date(start_year=2020, end_year=2025):
    """Generate random date"""
    start = datetime(start_year, 1, 1)
    end = datetime(end_year, 12, 31)
    delta = end - start
    random_days = random.randint(0, delta.days)
    return (start + timedelta(days=random_days)).strftime("%Y-%m-%d")

def generate_random_amount():
    """Generate random dollar amount"""
    amount = random.choice([50000, 75000, 100000, 150000, 200000, 250000, 500000, 750000, 1000000])
    return f"${amount:,}"

def create_legal_contract(filename, contract_id):
    """Create a PDF legal contract"""
    
    c = canvas.Canvas(filename, pagesize=letter)
    width, height = letter
    
    # Select random parties
    party_a = random.choice(PARTIES)
    party_b = random.choice([p for p in PARTIES if p != party_a])
    rep_a = random.choice(PARTY_REPRESENTATIVES)
    rep_b = random.choice([r for r in PARTY_REPRESENTATIVES if r != rep_a])
    
    # Generate contract details
    effective_date = generate_random_date(2023, 2024)
    termination_date = generate_random_date(2025, 2026)
    payment_amount = generate_random_amount()
    termination_clause = random.choice(TERMINATION_CLAUSES)
    
    # Title
    c.setFont("Helvetica-Bold", 16)
    c.drawString(inch, height - inch, f"SERVICE AGREEMENT #{contract_id}")
    
    # Contract body
    y = height - 1.5 * inch
    c.setFont("Helvetica", 11)
    
    lines = [
        "",
        f"This Service Agreement (the 'Agreement') is entered into on {effective_date}",
        f"between {party_a} ('Party A'), represented by {rep_a},",
        f"and {party_b} ('Party B'), represented by {rep_b}.",
        "",
        "WHEREAS, Party A desires to engage Party B to provide certain services;",
        "and WHEREAS, Party B agrees to provide such services under the terms herein.",
        "",
        "NOW, THEREFORE, in consideration of the mutual covenants contained herein,",
        "the parties agree as follows:",
        "",
        "1. SCOPE OF SERVICES",
        "Party B shall provide consulting and advisory services as detailed in Schedule A.",
        "",
        "2. COMPENSATION",
        f"Party A shall pay Party B a total fee of {payment_amount} for services rendered.",
        f"Payment shall be made in accordance with the payment schedule in Schedule B.",
        "",
        "3. TERM AND TERMINATION",
        f"This Agreement shall commence on {effective_date} and continue until {termination_date}",
        f"unless earlier terminated as provided herein. {termination_clause}.",
        "",
        "4. CONFIDENTIALITY",
        "Both parties agree to maintain confidentiality of all proprietary information",
        "disclosed during the term of this Agreement.",
        "",
        "5. GOVERNING LAW",
        "This Agreement shall be governed by the laws of the State of California.",
        "",
        "IN WITNESS WHEREOF, the parties have executed this Agreement as of the date",
        "first written above.",
        "",
        "",
        f"Party A: {party_a}",
        f"By: {rep_a}",
        f"Date: {effective_date}",
        "",
        f"Party B: {party_b}",
        f"By: {rep_b}",
        f"Date: {effective_date}"
    ]
    
    for line in lines:
        c.drawString(inch, y, line)
        y -= 0.25 * inch
        if y < inch:  # New page if needed
            c.showPage()
            y = height - inch
            c.setFont("Helvetica", 11)
    
    c.save()
    
    return {
        "filename": filename,
        "party_a": party_a,
        "party_b": party_b,
        "rep_a": rep_a,
        "rep_b": rep_b,
        "effective_date": effective_date,
        "termination_date": termination_date,
        "payment_amount": payment_amount,
        "termination_clause": termination_clause
    }

def generate_dataset(num_contracts=100, output_dir="sample_pdfs"):
    """Generate multiple sample contracts"""
    
    os.makedirs(output_dir, exist_ok=True)
    
    contracts_data = []
    
    print(f"Generating {num_contracts} sample legal contracts...")
    
    for i in range(num_contracts):
        filename = os.path.join(output_dir, f"contract_{i+1:03d}.pdf")
        contract_info = create_legal_contract(filename, f"2024-{i+1:04d}")
        contracts_data.append(contract_info)
        
        if (i + 1) % 10 == 0:
            print(f"Generated {i+1}/{num_contracts} contracts...")
    
    print(f"\n✓ Successfully generated {num_contracts} contracts in '{output_dir}/' folder")
    
    # Save metadata
    import json
    with open(os.path.join(output_dir, "contracts_metadata.json"), 'w') as f:
        json.dump(contracts_data, f, indent=2)
    
    print(f"✓ Saved metadata to '{output_dir}/contracts_metadata.json'")
    
    return contracts_data

if __name__ == "__main__":
    # Generate 100 sample contracts
    contracts = generate_dataset(num_contracts=100)
    
    print("\nSample contract entities:")
    print(f"Party A: {contracts[0]['party_a']}")
    print(f"Party B: {contracts[0]['party_b']}")
    print(f"Representative A: {contracts[0]['rep_a']}")
    print(f"Date: {contracts[0]['effective_date']}")
    print(f"Amount: {contracts[0]['payment_amount']}")
    print(f"Termination: {contracts[0]['termination_clause']}")
