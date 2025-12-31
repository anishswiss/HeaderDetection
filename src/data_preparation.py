"""
Data preparation script for extracting tables from PDFs and formatting for labeling.
Extracts tables using Camelot.

Label options:
- "H": Header row (converted to 1 for training)
- "D": Data row (converted to 0 for training)
- "N": Not part of table (filtered out during training, for titles, footers, captions, etc.)
"""
import os
import json
import camelot
import pandas as pd
from pathlib import Path
from typing import List, Dict, Optional
import re


class TableExtractor:
    """Extract tables from PDFs using Camelot."""
    
    def __init__(self, pdf_path: str):
        self.pdf_path = pdf_path
        self.pdf = None
    
    def extract_with_camelot(self) -> List[Dict]:
        """
        Extract tables using Camelot (better for structured tables).
        Returns list of tables, each as dict with 'rows' as arrays and 'page'.
        Tries 'lattice' first, then falls back to 'stream' if no tables found.
        """
        tables = []
        pdf_name = Path(self.pdf_path).stem
        
        def process_camelot_tables(camelot_tables, flavor_name):
            """Helper function to process Camelot tables."""
            processed_tables = []
            for table_idx, table in enumerate(camelot_tables):
                if table.df is not None and not table.df.empty:
                    # Convert DataFrame to array of arrays (max 10 rows)
                    rows = []
                    for idx, (_, row) in enumerate(table.df.iterrows()):
                        if idx >= 10:  # Limit to max 10 rows
                            break
                        # Convert row to array
                        row_array = [
                            str(cell).strip() if pd.notna(cell) else ""
                            for cell in row
                        ]
                        # Only add non-empty rows
                        if any(cell for cell in row_array):
                            rows.append(row_array)
                    
                    if rows:
                        table_id = f"{pdf_name}_p{table.page}_t{table_idx}"
                        # Default labels: first row as "H", rest as "D"
                        labels = ["H"] + ["D"] * (len(rows) - 1) if len(rows) > 0 else []
                        
                        processed_tables.append({
                            'table_id': table_id,
                            'rows': rows,
                            'labels': labels,
                            'page': table.page,
                            'table_index': table_idx,
                            'source': f'camelot_{flavor_name}',
                            'pdf_file': os.path.basename(self.pdf_path)
                        })
            return processed_tables
        
        # Try lattice mode first (for tables with clear lines)
        try:
            camelot_tables = camelot.read_pdf(
                self.pdf_path,
                pages='all',
                flavor='lattice'
            )
            tables = process_camelot_tables(camelot_tables, 'lattice')
        except Exception as e:
            print(f"Error extracting with Camelot lattice from {self.pdf_path}: {e}")
        
        # Fallback to stream mode if no tables found with lattice
        if not tables:
            try:
                camelot_tables = camelot.read_pdf(
                    self.pdf_path,
                    pages='all',
                    flavor='stream'
                )
                tables = process_camelot_tables(camelot_tables, 'stream')
            except Exception as e:
                print(f"Error extracting with Camelot stream from {self.pdf_path}: {e}")
        
        return tables
    
    def extract_tables(self) -> List[Dict]:
        """
        Extract tables using Camelot.
        
        Returns:
            List of extracted tables.
        """
        return self.extract_with_camelot()


def extract_all_tables_from_pdfs(
    pdfs_dir: str,
    extracted_tables_dir: str
):
    """
    Extract all tables from all PDFs in a directory.
    Saves extracted tables grouped by PDF with labels included.
    
    Args:
        pdfs_dir: Directory containing PDF files
        extracted_tables_dir: Directory to save extracted tables (one JSON per PDF)
    """
    pdf_files = list(Path(pdfs_dir).glob("*.pdf"))
    
    if not pdf_files:
        print(f"No PDF files found in {pdfs_dir}")
        return
    
    # Create output directory
    os.makedirs(extracted_tables_dir, exist_ok=True)
    
    print(f"Found {len(pdf_files)} PDF files")
    
    total_tables = 0
    
    for pdf_file in pdf_files:
        pdf_name = pdf_file.stem  # Filename without extension
        print(f"\nProcessing: {pdf_file.name}")
        
        extractor = TableExtractor(str(pdf_file))
        tables = extractor.extract_tables()
        
        print(f"  Extracted {len(tables)} tables")
        
        if tables:
            # Save extracted tables for this PDF
            extracted_file = os.path.join(extracted_tables_dir, f"{pdf_name}.json")
            with open(extracted_file, 'w', encoding='utf-8') as f:
                json.dump({
                    'pdf_file': pdf_file.name,
                    'tables': [
                        {
                            'table_id': table['table_id'],
                            'rows': table['rows'],
                            'labels': table['labels'],
                            'page': table['page'],
                            'table_index': table['table_index'],
                            'source': table['source']
                        }
                        for table in tables
                    ]
                }, f, ensure_ascii=False, indent=2)
            
            print(f"  Saved: {extracted_file} ({len(tables)} tables)")
            total_tables += len(tables)
    
    print(f"\nExtracted {total_tables} tables total from {len(pdf_files)} PDFs")
    print(f"\nNext steps:")
    print(f"1. Review extracted tables in: {extracted_tables_dir}")
    print(f"2. Update labels in each table:")
    print(f"   - 'H' for header rows")
    print(f"   - 'D' for data rows")
    print(f"   - 'N' for rows not part of the table (titles, footers, captions, etc.)")
    print(f"3. Run combine_tables_for_training() to create training data")


def combine_tables_for_training(
    extracted_tables_dir: str,
    output_file: str
):
    """
    Combine extracted tables (with labels) to create training JSONL.
    Converts "H"/"D" labels to 1/0 format for training.
    Filters out rows labeled "N" (Not part of table).
    
    Label options:
    - "H": Header row (converted to 1)
    - "D": Data row (converted to 0)
    - "N": Not part of table (filtered out, not included in training)
    
    Args:
        extracted_tables_dir: Directory with extracted table JSON files
        output_file: Output JSONL file for training
    """
    extracted_files = list(Path(extracted_tables_dir).glob("*.json"))
    
    if not extracted_files:
        print(f"No extracted table files found in {extracted_tables_dir}")
        return
    
    training_examples = []
    filtered_rows_count = 0
    
    for extracted_file in extracted_files:
        # Load extracted tables
        try:
            with open(extracted_file, 'r', encoding='utf-8') as f:
                extracted_data = json.load(f)
        except json.JSONDecodeError as e:
            print(f"  WARNING: Skipping {extracted_file.name} due to JSON error: {e}")
            continue
        
        # Process each table
        for table in extracted_data.get('tables', []):
            rows = table.get('rows', [])
            labels = table.get('labels', [])
            
            # Ensure labels match rows length
            if len(labels) != len(rows):
                # Pad or truncate labels
                if len(labels) < len(rows):
                    labels.extend(["D"] * (len(rows) - len(labels)))  # Default to DATA
                else:
                    labels = labels[:len(rows)]
            
            # Filter out rows labeled "N" (Not part of table)
            filtered_rows = []
            filtered_labels = []
            for row, label in zip(rows, labels):
                if label.upper() == "N":
                    filtered_rows_count += 1
                    continue  # Skip rows not part of table
                filtered_rows.append(row)
                filtered_labels.append(label)
            
            # Skip tables with no valid rows after filtering
            if not filtered_rows:
                continue
            
            # Convert "H"/"D" labels to 1/0
            numeric_labels = [1 if label.upper() == "H" else 0 for label in filtered_labels]
            
            # Convert rows to strings (join cells with " | " for training)
            row_strings = [
                " | ".join([str(cell) for cell in row])
                for row in filtered_rows
            ]
            
            # Add to training examples
            training_examples.append({
                'rows': row_strings,
                'labels': numeric_labels,
                'metadata': {
                    'pdf_file': extracted_data['pdf_file'],
                    'table_id': table.get('table_id'),
                    'table_index': table.get('table_index'),
                    'page': table.get('page'),
                    'source': table.get('source')
                }
            })
    
    # Save to JSONL
    with open(output_file, 'w', encoding='utf-8') as f:
        for example in training_examples:
            json.dump(example, f, ensure_ascii=False)
            f.write('\n')
    
    print(f"\nCreated training file: {output_file}")
    print(f"Total examples: {len(training_examples)}")
    if filtered_rows_count > 0:
        print(f"Filtered out {filtered_rows_count} rows labeled 'N' (Not part of table)")


if __name__ == "__main__":
    import sys
    
    # Default paths
    pdfs_dir = "src/train/pdfs"
    extracted_tables_dir = "src/train/extracted_tables"
    output_file = "src/train/training_data.jsonl"
    
    if len(sys.argv) > 1:
        command = sys.argv[1]
        
        if command == "extract":
            # Extract tables with labels
            print("=" * 60)
            print("Table Extraction from PDFs (using Camelot)")
            print("=" * 60)
            extract_all_tables_from_pdfs(
                pdfs_dir=pdfs_dir,
                extracted_tables_dir=extracted_tables_dir
            )
        
        elif command == "combine":
            # Combine extracted tables for training
            print("=" * 60)
            print("Combining Tables for Training")
            print("=" * 60)
            combine_tables_for_training(
                extracted_tables_dir=extracted_tables_dir,
                output_file=output_file
            )
        
        else:
            print("Usage:")
            print("  python src/data_preparation.py extract  - Extract tables with default labels")
            print("  python src/data_preparation.py combine - Combine tables into training data")
    else:
        # Default: extract tables
        print("=" * 60)
        print("Table Extraction from PDFs (using Camelot)")
        print("=" * 60)
        extract_all_tables_from_pdfs(
            pdfs_dir=pdfs_dir,
            extracted_tables_dir=extracted_tables_dir
        )

