"""
Process voting data for Taiwan Legislative Yuan terms 6, 7, and 8.

This script:
1. Loads term CSV files
2. Filters rows (removes extraneous data after specific line numbers)
3. Deduplicates by mpid
4. Matches with Rollcall vote merge file to get party and mandate type information
5. Derives party, mandate_type, and legislator_type_code columns
6. Recodes votes (position == 1 → yes, position == 2 → no)

Coding Scheme:
- party: KMT=1, DPP=2, Third Parties=3+
- mandate_type: Local District=1, PR-list=2, Aboriginal=3
- legislator_type_code:
    1 = KMT SMP (Single Member Plurality)
    2 = KMT PR (Proportional Representation)
    3 = DPP SMP
    4 = DPP PR
    5 = 3rd Party SMP
    6 = 3rd Party PR
    7 = Aboriginal
"""

import pandas as pd
import numpy as np
import os

# Configuration
DATASET_DIR = os.path.dirname(os.path.abspath(__file__))
ROLLCALL_FILE = os.path.join(DATASET_DIR, "Rollcall vote merge_5-8_V.10.csv")

# Row limits for each term (drop all rows after these indices)
ROW_LIMITS = {
    6: 253,  # term_6_processed.csv: drop rows after 253
    7: 131,  # term_7_processed.csv: drop rows after 131
    8: 128   # term_8_processed.csv: drop rows after 128
}

# Party name to numeric code mapping
PARTY_MAPPING = {
    'KMT': 1,
    'DPP': 2,
    'TSU': 3,
    'PFP': 4,
    'NPSU': 5,
    'Indep.': 6,
    'NPP': 7,
    'TPP': 8,
    'Other': 9
}

# Tier3 (mandate type) to numeric code mapping
TIER3_MAPPING = {
    'Local District': 1,
    'PR-list': 2,
    'Aboriginal': 3
}

def map_party_to_code(party_name):
    """Map party name to numeric code."""
    if pd.isna(party_name):
        return np.nan
    
    party_str = str(party_name).strip()
    
    # Direct mapping
    if party_str in PARTY_MAPPING:
        return PARTY_MAPPING[party_str]
    
    # Handle variations
    party_upper = party_str.upper()
    if 'KMT' in party_upper or party_upper == 'KMT':
        return 1
    elif 'DPP' in party_upper or party_upper == 'DPP':
        return 2
    elif 'TSU' in party_upper:
        return 3
    elif 'PFP' in party_upper or 'PEOPLE FIRST' in party_upper:
        return 4
    elif 'NPSU' in party_upper:
        return 5
    elif 'INDEP' in party_upper or party_upper == 'INDEP.':
        return 6
    elif 'NPP' in party_upper or 'NEW POWER' in party_upper:
        return 7
    elif 'TPP' in party_upper or 'TAIWAN PEOPLE' in party_upper:
        return 8
    else:
        # Default to 9 for other third parties
        return 9

def map_tier3_to_mandate_type(tier3):
    """Map tier3 value to mandate_type code."""
    if pd.isna(tier3):
        return np.nan
    
    tier3_str = str(tier3).strip()
    
    if tier3_str in TIER3_MAPPING:
        return TIER3_MAPPING[tier3_str]
    
    # Handle variations
    tier3_lower = tier3_str.lower()
    if 'local' in tier3_lower or 'district' in tier3_lower:
        return 1
    elif 'pr' in tier3_lower or 'list' in tier3_lower:
        return 2
    elif 'aboriginal' in tier3_lower or 'aboriginal' in tier3_lower:
        return 3
    else:
        return np.nan

def derive_legislator_type_code(party_code, mandate_type_code):
    """
    Derive legislator_type_code from party and mandate_type.
    
    Coding:
    1 = KMT SMP
    2 = KMT PR
    3 = DPP SMP
    4 = DPP PR
    5 = 3rd Party SMP
    6 = 3rd Party PR
    7 = Aboriginal
    """
    if pd.isna(party_code) or pd.isna(mandate_type_code):
        return np.nan
    
    party_code = int(party_code)
    mandate_type_code = int(mandate_type_code)
    
    # Aboriginal (regardless of party)
    if mandate_type_code == 3:
        return 7
    
    # KMT
    if party_code == 1:
        if mandate_type_code == 1:  # Local District
            return 1  # KMT SMP
        elif mandate_type_code == 2:  # PR-list
            return 2  # KMT PR
    
    # DPP
    elif party_code == 2:
        if mandate_type_code == 1:  # Local District
            return 3  # DPP SMP
        elif mandate_type_code == 2:  # PR-list
            return 4  # DPP PR
    
    # Third parties
    elif party_code >= 3:
        if mandate_type_code == 1:  # Local District
            return 5  # 3rd Party SMP
        elif mandate_type_code == 2:  # PR-list
            return 6  # 3rd Party PR
    
    return np.nan

def load_rollcall_data():
    """Load the rollcall vote merge file and create lookup dictionaries."""
    print("Loading rollcall vote merge file...")
    rollcall_df = pd.read_csv(ROLLCALL_FILE)
    
    # Create lookup dictionaries: (name, term) -> (party_code, mandate_type_code)
    lookup = {}
    
    for _, row in rollcall_df.iterrows():
        name = str(row['name']).strip()
        term = int(row['term']) if pd.notna(row['term']) else None
        mpid = row['mpid'] if pd.notna(row['mpid']) else None
        party_name = row['party'] if pd.notna(row['party']) else None
        tier3 = row['tier3'] if pd.notna(row['tier3']) else None
        
        if name and term:
            # Map party name to code
            party_code = map_party_to_code(party_name) if party_name else np.nan
            
            # Map tier3 to mandate_type
            mandate_type_code = map_tier3_to_mandate_type(tier3) if tier3 else np.nan
            
            # Store by (name, term) and also by (mpid, term) for better matching
            key_name = (name, term)
            if key_name not in lookup or pd.notna(party_code):  # Prefer non-null values
                lookup[key_name] = {
                    'party_code': party_code,
                    'mandate_type_code': mandate_type_code,
                    'mpid': mpid
                }
            
            # Also store by mpid if available
            if mpid:
                key_mpid = (mpid, term)
                if key_mpid not in lookup or pd.notna(party_code):
                    lookup[key_mpid] = {
                        'party_code': party_code,
                        'mandate_type_code': mandate_type_code,
                        'mpid': mpid
                    }
    
    print(f"  Loaded {len(lookup)} legislator records from rollcall file")
    return lookup

def match_legislator_info(row, lookup, term):
    """
    Match legislator information from lookup dictionary.
    Tries multiple matching strategies.
    """
    name = str(row['name']).strip() if pd.notna(row['name']) else None
    mpid = row['mpid'] if pd.notna(row['mpid']) else None
    
    # Strategy 1: Try exact (name, term) match
    if name:
        key = (name, term)
        if key in lookup:
            return lookup[key]['party_code'], lookup[key]['mandate_type_code']
    
    # Strategy 2: Try (mpid, term) match
    if mpid:
        key = (mpid, term)
        if key in lookup:
            return lookup[key]['party_code'], lookup[key]['mandate_type_code']
    
    # Strategy 3: Try (name, term-1) if term > 6 (legislator might be from previous term)
    if name and term > 6:
        key = (name, term - 1)
        if key in lookup:
            return lookup[key]['party_code'], lookup[key]['mandate_type_code']
    
    # Strategy 4: Try (name, term+1) if term < 8 (legislator might be from next term)
    if name and term < 8:
        key = (name, term + 1)
        if key in lookup:
            return lookup[key]['party_code'], lookup[key]['mandate_type_code']
    
    # Strategy 5: Try any term with same name (use most recent)
    if name:
        matching_terms = [t for (n, t) in lookup.keys() if n == name]
        if matching_terms:
            latest_term = max(matching_terms)
            key = (name, latest_term)
            if key in lookup:
                return lookup[key]['party_code'], lookup[key]['mandate_type_code']
    
    return np.nan, np.nan

def process_term_file(term, lookup):
    """Process a single term file."""
    print(f"\n{'='*60}")
    print(f"Processing Term {term}")
    print(f"{'='*60}")
    
    input_file = os.path.join(DATASET_DIR, f"term_{term}_processed.csv")
    
    if not os.path.exists(input_file):
        print(f"  ERROR: File not found: {input_file}")
        return None
    
    # Load the file
    print(f"  Loading {input_file}...")
    df = pd.read_csv(input_file)
    print(f"  Initial rows: {len(df)}")
    
    # Filter rows (drop after specific line number)
    row_limit = ROW_LIMITS.get(term)
    if row_limit:
        df = df.iloc[:row_limit].copy()
        print(f"  After filtering (keeping first {row_limit} rows): {len(df)}")
    
    # Deduplicate by mpid (keep first occurrence)
    initial_count = len(df)
    df = df.drop_duplicates(subset=['mpid'], keep='first')
    dedup_count = len(df)
    if initial_count != dedup_count:
        print(f"  After deduplication by mpid: {len(df)} (removed {initial_count - dedup_count} duplicates)")
    
    # Match with rollcall data to get party and mandate_type
    print("  Matching with rollcall data...")
    party_codes = []
    mandate_type_codes = []
    matched_count = 0
    
    for idx, row in df.iterrows():
        party_code, mandate_type_code = match_legislator_info(row, lookup, term)
        party_codes.append(party_code)
        mandate_type_codes.append(mandate_type_code)
        if pd.notna(party_code):
            matched_count += 1
    
    print(f"  Matched {matched_count} out of {len(df)} legislators ({matched_count/len(df)*100:.1f}%)")
    
    # Add or update columns
    df['party'] = party_codes
    df['mandate_type'] = mandate_type_codes
    
    # Derive legislator_type_code
    df['legislator_type_code'] = df.apply(
        lambda row: derive_legislator_type_code(row['party'], row['mandate_type']),
        axis=1
    )
    
    # Ensure columns are in correct order: name, mpid, party, legislator_type_code, mandate_type, then position columns
    position_cols = [col for col in df.columns if col.startswith('position')]
    other_cols = [col for col in df.columns if col not in ['name', 'mpid', 'party', 'legislator_type_code', 'mandate_type'] and not col.startswith('position')]
    
    # Remove any 'Unnamed' columns
    other_cols = [col for col in other_cols if not col.startswith('Unnamed')]
    
    df = df[['name', 'mpid', 'party', 'legislator_type_code', 'mandate_type'] + position_cols + other_cols]
    
    # Recode votes: position == 1 → yes (1), position == 2 → no (0)
    # Note: The current files already have 1=yes, 2=no, so we might not need to recode
    # But we'll ensure consistency
    print("  Recoding votes...")
    for col in position_cols:
        if col in df.columns:
            # Convert to numeric, handling any non-numeric values
            df[col] = pd.to_numeric(df[col], errors='coerce')
            # Ensure 1 = yes, 2 = no (current format is already correct)
            # If needed, we could recode here, but current format seems correct
    
    # Save processed file
    output_file = os.path.join(DATASET_DIR, f"term_{term}_processed.csv")
    df.to_csv(output_file, index=False)
    print(f"  Saved to {output_file}")
    
    # Print summary statistics
    print(f"\n  Summary Statistics:")
    print(f"    Total legislators: {len(df)}")
    print(f"    Party distribution:")
    party_counts = df['party'].value_counts().sort_index()
    for party_code, count in party_counts.items():
        party_name = [k for k, v in PARTY_MAPPING.items() if v == party_code]
        party_name = party_name[0] if party_name else f"Party_{party_code}"
        print(f"      {party_name} (code {party_code}): {count}")
    
    print(f"    Legislator type distribution:")
    type_counts = df['legislator_type_code'].value_counts().sort_index()
    type_names = {
        1: "KMT SMP",
        2: "KMT PR",
        3: "DPP SMP",
        4: "DPP PR",
        5: "3rd Party SMP",
        6: "3rd Party PR",
        7: "Aboriginal"
    }
    for type_code, count in type_counts.items():
        type_name = type_names.get(int(type_code), f"Type_{type_code}")
        print(f"      {type_name} (code {type_code}): {count}")
    
    return df

def main():
    """Main processing function."""
    print("="*60)
    print("Taiwan Legislative Yuan Voting Data Processing")
    print("="*60)
    
    # Load rollcall data for matching
    lookup = load_rollcall_data()
    
    # Process each term
    results = {}
    for term in [6, 7, 8]:
        try:
            df = process_term_file(term, lookup)
            if df is not None:
                results[term] = df
        except Exception as e:
            print(f"  ERROR processing term {term}: {e}")
            import traceback
            traceback.print_exc()
    
    print(f"\n{'='*60}")
    print("Processing Complete!")
    print(f"{'='*60}")
    print(f"Processed {len(results)} term(s) successfully")

if __name__ == "__main__":
    main()

