# Table Row Labeling UI

A web-based UI for labeling and editing table rows extracted by Camelot. This interface allows you to:
- Label each row as **H** (Header), **D** (Data), or **N** (Not part of table)
- Edit row content directly in the UI
- Save changes back to JSON files

## How to Run

1. Make sure Flask is installed:
   ```bash
   pip install flask
   ```

2. Navigate to the project root directory

3. Run the UI:
   ```bash
   python ui/app.py
   ```

4. Open your browser and go to:
   ```
   http://127.0.0.1:5001
   ```

## Usage

1. **Select a JSON file** from the dropdown menu (files are loaded from `src/train/extracted_tables/`)

2. **View the tables** - Each table shows all rows with their current labels and editable cells

3. **Change labels** - Use the dropdown next to each row to select H, D, or N

4. **Edit row content** - Click on any cell to edit its content directly in the textarea

5. **Save changes** - Click the "Save Changes" button to update the JSON file with both labels and edited content

## Features

- Color-coded labels (yellow for H, blue for D, red for N)
- Editable row cells with textareas
- Real-time updates as you type
- Automatic saving to JSON files
- Clean, modern interface
- Responsive design

## File Structure

```
ui/
├── app.py              # Flask application
├── templates/
│   └── index.html      # Main UI template
└── README.md           # This file
```

