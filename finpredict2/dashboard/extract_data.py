import pandas as pd
import json
from pathlib import Path

csv_path = Path("data/processed/features_dataset.csv")
js_output_path = Path("dashboard/data.js")

def extract_all_tickers():
    if not csv_path.exists():
        print(f"Error: {csv_path} not found.")
        return

    # Load the CSV
    df = pd.read_csv(csv_path)
    
    # Sort by date to ensure chronological order
    df['date'] = pd.to_datetime(df['date'])
    df = df.sort_values(['ticker', 'date'])
    df['date'] = df['date'].dt.strftime('%Y-%m-%d')

    # Group by instrument or ticker
    # The user mentioned 16 tickers, let's use 'instrument' as the key for the display name if possible
    # but 'ticker' is more reliable for IDs.
    
    all_data = {}
    
    # Get distinct instruments and their respective tickers
    instruments = df['instrument'].unique()
    
    for inst in instruments:
        # Get last 20 rows for this instrument
        inst_df = df[df['instrument'] == inst].tail(20)
        
        # Convert to list of dicts
        records = inst_df.to_dict('records')
        
        # Add to main dict
        all_data[inst] = records

    # Write to data.js
    with open(js_output_path, 'w', encoding='utf-8') as f:
        f.write("const dashboardData = ")
        json.dump(all_data, f, ensure_ascii=False, indent=4)
        f.write(";")

    print(f"Successfully updated {js_output_path} with {len(all_data)} instruments.")

if __name__ == "__main__":
    extract_all_tickers()
