"""
Web UI for labeling table rows extracted by Camelot.
Allows users to select H/D/N labels for each row and save to JSON files.
"""
import os
import json
from pathlib import Path
from flask import Flask, render_template, request, jsonify

app = Flask(__name__)

# Path to extracted tables directory (relative to project root)
PROJECT_ROOT = Path(__file__).parent.parent
EXTRACTED_TABLES_DIR = PROJECT_ROOT / "src" / "train" / "extracted_tables"


@app.route('/')
def index():
    """Main page - list all JSON files."""
    json_files = sorted([f.name for f in EXTRACTED_TABLES_DIR.glob("*.json")])
    return render_template('index.html', json_files=json_files)


@app.route('/api/files')
def get_files():
    """API endpoint to get list of JSON files."""
    json_files = sorted([f.name for f in EXTRACTED_TABLES_DIR.glob("*.json")])
    return jsonify(json_files)


@app.route('/api/table/<filename>')
def get_table(filename):
    """API endpoint to get table data from a JSON file."""
    file_path = EXTRACTED_TABLES_DIR / filename
    
    if not file_path.exists():
        return jsonify({'error': 'File not found'}), 404
    
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        return jsonify(data)
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/api/save/<filename>', methods=['POST'])
def save_labels(filename):
    """API endpoint to save updated labels and row content to JSON file."""
    file_path = EXTRACTED_TABLES_DIR / filename
    
    if not file_path.exists():
        return jsonify({'error': 'File not found'}), 404
    
    try:
        # Get updated data from request
        updated_data = request.json
        
        if not updated_data:
            return jsonify({'error': 'No data provided'}), 400
        
        # Count tables and rows for feedback
        num_tables = len(updated_data.get('tables', []))
        total_rows = sum(len(table.get('rows', [])) for table in updated_data.get('tables', []))
        
        # Save to file
        with open(file_path, 'w', encoding='utf-8') as f:
            json.dump(updated_data, f, ensure_ascii=False, indent=2)
        
        return jsonify({
            'success': True, 
            'message': f'Saved {total_rows} rows across {num_tables} table(s) to {filename}',
            'filename': filename,
            'tables_count': num_tables,
            'rows_count': total_rows
        })
    except json.JSONDecodeError as e:
        return jsonify({'error': f'Invalid JSON data: {str(e)}'}), 400
    except PermissionError:
        return jsonify({'error': 'Permission denied: Cannot write to file'}), 403
    except Exception as e:
        return jsonify({'error': f'Error saving file: {str(e)}'}), 500


@app.route('/api/delete/<filename>', methods=['DELETE'])
def delete_file(filename):
    """API endpoint to delete a JSON file."""
    file_path = EXTRACTED_TABLES_DIR / filename
    
    if not file_path.exists():
        return jsonify({'error': 'File not found'}), 404
    
    try:
        # Delete the file
        file_path.unlink()
        
        return jsonify({
            'success': True,
            'message': f'File {filename} deleted successfully',
            'filename': filename
        })
    except PermissionError:
        return jsonify({'error': 'Permission denied: Cannot delete file'}), 403
    except Exception as e:
        return jsonify({'error': f'Error deleting file: {str(e)}'}), 500


if __name__ == '__main__':
    print("=" * 60)
    print("Table Labeling UI")
    print("=" * 60)
    print(f"Extracted tables directory: {EXTRACTED_TABLES_DIR}")
    print(f"Starting server on http://127.0.0.1:5001")
    print("=" * 60)
    
    app.run(debug=True, host='127.0.0.1', port=5001)

