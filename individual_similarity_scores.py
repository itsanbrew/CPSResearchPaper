#!/usr/bin/env python3
"""
Individual-level similarity score analysis for 3rd Party PR legislators.

This script calculates similarity scores for each 3rd Party PR legislator
with each major party group (KMT PR, KMT Local, DPP PR, DPP Local).
"""

import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings('ignore')

print("="*80)
print("INDIVIDUAL-LEVEL SIMILARITY SCORE ANALYSIS")
print("="*80)

def analyze_term(term):
    """Calculate individual similarity scores for a single term."""
    print(f"\n{'='*80}")
    print(f"ANALYZING TERM {term}")
    print(f"{'='*80}")
    
    # ========================================================================
    # Step 1: Data Preparation
    # ========================================================================
    print(f"\nStep 1: Loading and preparing data for Term {term}...")
    
    filename = f"term_{term}_processed.csv"
    df = pd.read_csv(filename)
    
    print(f"  Loaded {len(df)} legislators")
    
    # Filter: exclude only type 7 (Aboriginal)
    # Include: 1=KMT-SMP, 2=KMT-PR, 3=DPP-SMP, 4=DPP-PR, 5=3rd Party-SMP, 6=3rd Party-PR
    df = df[
        (df['legislator_type_code'].isin([1, 2, 3, 4, 5, 6])) &
        (df['legislator_type_code'].notna())
    ].copy()
    
    print(f"  After filtering (types 1-6, excluding 7=Aboriginal): {len(df)} legislators")
    
    # Get position columns (votes)
    position_cols = [col for col in df.columns if col.startswith('position')]
    print(f"  Found {len(position_cols)} votes (bills)")
    
    # Create long format: one row per legislator-vote
    print(f"  Reshaping data to long format...")
    
    # Prepare legislator metadata
    legislator_info = df[['name', 'mpid', 'legislator_type_code', 'party']].copy()
    legislator_info['legislator_id'] = range(len(legislator_info))
    
    # Reshape to long format
    vote_data_list = []
    for idx, row in df.iterrows():
        legislator_id = idx
        for vote_col in position_cols:
            vote_value = row[vote_col]
            if pd.notna(vote_value):
                # Convert: 1=yes (keep as 1), 2=no (convert to 0)
                binary_vote = 1 if vote_value == 1 else 0
                vote_data_list.append({
                    'legislator_id': legislator_id,
                    'bill_id': vote_col,
                    'position': binary_vote
                })
    
    vote_df = pd.DataFrame(vote_data_list)
    
    # Merge with legislator info
    vote_df = vote_df.merge(legislator_info[['legislator_id', 'name', 'mpid', 'legislator_type_code', 'party']], 
                           on='legislator_id', how='left')
    
    print(f"  Created {len(vote_df)} legislator-vote records")
    
    # ========================================================================
    # Step 2: Create Vote Matrix and Calculate Pairwise Agreement
    # ========================================================================
    print(f"\nStep 2: Creating vote matrix and calculating pairwise agreement...")
    
    # Create vote matrix: rows=legislators, columns=bills
    vote_matrix = vote_df.pivot_table(
        index='legislator_id',
        columns='bill_id',
        values='position',
        fill_value=np.nan
    )
    
    print(f"  Vote matrix shape: {vote_matrix.shape} (legislators x bills)")
    
    # Get legislator types for the matrix
    legislator_types = vote_df.groupby('legislator_id')['legislator_type_code'].first()
    legislator_parties = vote_df.groupby('legislator_id')['party'].first()
    
    # Calculate pairwise agreement matrix
    print(f"  Calculating pairwise agreement rates...")
    n_legislators = len(vote_matrix)
    agreement_matrix = np.full((n_legislators, n_legislators), np.nan)
    
    for i in range(n_legislators):
        for j in range(i, n_legislators):
            if i == j:
                agreement_matrix[i, j] = 1.0  # Perfect agreement with self
            else:
                # Get votes for both legislators
                votes_i = vote_matrix.iloc[i].values
                votes_j = vote_matrix.iloc[j].values
                
                # Find bills where both voted (not NaN)
                both_voted = ~(np.isnan(votes_i) | np.isnan(votes_j))
                
                if both_voted.sum() > 0:
                    # Calculate agreement (same vote = 1, different = 0)
                    agreements = (votes_i[both_voted] == votes_j[both_voted]).astype(float)
                    agreement_rate = agreements.mean()
                    agreement_matrix[i, j] = agreement_rate
                    agreement_matrix[j, i] = agreement_rate  # Symmetric
    
    print(f"  Calculated agreement matrix: {agreement_matrix.shape}")
    
    # ========================================================================
    # Step 3: Calculate Individual Similarity Scores for 3rd Party PR
    # ========================================================================
    print(f"\nStep 3: Calculating individual similarity scores for 3rd Party PR legislators...")
    
    # Get legislator IDs by type
    # New coding: 1=KMT-SMP, 2=KMT-PR, 3=DPP-SMP, 4=DPP-PR, 5=3rd Party-SMP, 6=3rd Party-PR
    type_1_ids = legislator_types[legislator_types == 1].index.tolist()  # KMT SMP
    type_2_ids = legislator_types[legislator_types == 2].index.tolist()  # KMT PR
    type_3_ids = legislator_types[legislator_types == 3].index.tolist()  # DPP SMP
    type_4_ids = legislator_types[legislator_types == 4].index.tolist()  # DPP PR
    type_6_ids = legislator_types[legislator_types == 6].index.tolist()  # 3rd Party PR
    
    print(f"  Legislator counts:")
    print(f"    KMT SMP: {len(type_1_ids)}")
    print(f"    KMT PR: {len(type_2_ids)}")
    print(f"    DPP SMP: {len(type_3_ids)}")
    print(f"    DPP PR: {len(type_4_ids)}")
    print(f"    3rd Party PR: {len(type_6_ids)}")
    
    if len(type_6_ids) == 0:
        print(f"  WARNING: No 3rd Party PR legislators in Term {term}")
        return None
    
    # For each 3rd Party PR legislator, calculate average agreement with each group
    results_list = []
    
    for third_party_id in type_6_ids:
        third_party_name = legislator_info[legislator_info['legislator_id'] == third_party_id]['name'].iloc[0]
        third_party_party = legislator_info[legislator_info['legislator_id'] == third_party_id]['party'].iloc[0]
        
        # Calculate average agreement with KMT PR (type 2)
        kmt_pr_agreements = [agreement_matrix[third_party_id, other_id] 
                            for other_id in type_2_ids 
                            if not np.isnan(agreement_matrix[third_party_id, other_id])]
        kmt_pr_score = np.mean(kmt_pr_agreements) if len(kmt_pr_agreements) > 0 else np.nan
        
        # Calculate average agreement with KMT Local/SMP (type 1)
        kmt_local_agreements = [agreement_matrix[third_party_id, other_id] 
                               for other_id in type_1_ids 
                               if not np.isnan(agreement_matrix[third_party_id, other_id])]
        kmt_local_score = np.mean(kmt_local_agreements) if len(kmt_local_agreements) > 0 else np.nan
        
        # Calculate average agreement with DPP PR (type 4)
        dpp_pr_agreements = [agreement_matrix[third_party_id, other_id] 
                            for other_id in type_4_ids 
                            if not np.isnan(agreement_matrix[third_party_id, other_id])]
        dpp_pr_score = np.mean(dpp_pr_agreements) if len(dpp_pr_agreements) > 0 else np.nan
        
        # Calculate average agreement with DPP Local/SMP (type 3)
        dpp_local_agreements = [agreement_matrix[third_party_id, other_id] 
                               for other_id in type_3_ids 
                               if not np.isnan(agreement_matrix[third_party_id, other_id])]
        dpp_local_score = np.mean(dpp_local_agreements) if len(dpp_local_agreements) > 0 else np.nan
        
        results_list.append({
            'name': third_party_name,
            'party': third_party_party,
            'term': term,
            'KMT_PR_similarity': kmt_pr_score,
            'KMT_Local_similarity': kmt_local_score,
            'DPP_PR_similarity': dpp_pr_score,
            'DPP_Local_similarity': dpp_local_score
        })
    
    results_df = pd.DataFrame(results_list)
    print(f"  Calculated similarity scores for {len(results_df)} 3rd Party PR legislators")
    
    return results_df

# ============================================================================
# Main Analysis
# ============================================================================

all_results = []

for term in [6, 7, 8]:
    result = analyze_term(term)
    if result is not None:
        all_results.append(result)

# Combine all terms
if len(all_results) > 0:
    combined_results = pd.concat(all_results, ignore_index=True)
    
    print(f"\n{'='*80}")
    print("FINAL RESULTS")
    print(f"{'='*80}")
    
    print(f"\nTotal 3rd Party PR legislators analyzed: {len(combined_results)}")
    
    # Reorder columns as requested (exact specification)
    output_df = combined_results[['name', 'party', 'term',
                                  'KMT_PR_similarity', 'KMT_Local_similarity',
                                  'DPP_PR_similarity', 'DPP_Local_similarity']].copy()
    
    # Rename columns to match requested format
    output_df.columns = ['name', 'party', 'term',
                        'KMT-PR similarity score',
                        'KMT-Local similarity score',
                        'DPP-PR similarity score',
                        'DPP-Local similarity score']
    
    # Round similarity scores to 4 decimal places
    similarity_cols = ['KMT-PR similarity score', 'KMT-Local similarity score', 
                       'DPP-PR similarity score', 'DPP-Local similarity score']
    for col in similarity_cols:
        output_df[col] = output_df[col].round(4)
    
    # Add comparison columns
    # Check if KMT-PR > KMT-SMP (handling NaN values)
    output_df['KMT_PR_higher_than_SMP'] = (
        (output_df['KMT-PR similarity score'] > output_df['KMT-Local similarity score']) &
        (output_df['KMT-PR similarity score'].notna()) &
        (output_df['KMT-Local similarity score'].notna())
    )
    
    # Check if DPP-PR > DPP-SMP (handling NaN values)
    output_df['DPP_PR_higher_than_SMP'] = (
        (output_df['DPP-PR similarity score'] > output_df['DPP-Local similarity score']) &
        (output_df['DPP-PR similarity score'].notna()) &
        (output_df['DPP-Local similarity score'].notna())
    )
    
    # Convert boolean to Yes/No for readability
    output_df['KMT_PR_higher_than_SMP'] = output_df['KMT_PR_higher_than_SMP'].map({True: 'Yes', False: 'No'})
    output_df['DPP_PR_higher_than_SMP'] = output_df['DPP_PR_higher_than_SMP'].map({True: 'Yes', False: 'No'})
    
    # For rows with NaN values, set to 'N/A'
    output_df.loc[output_df['KMT-PR similarity score'].isna() | output_df['KMT-Local similarity score'].isna(), 
                  'KMT_PR_higher_than_SMP'] = 'N/A'
    output_df.loc[output_df['DPP-PR similarity score'].isna() | output_df['DPP-Local similarity score'].isna(), 
                  'DPP_PR_higher_than_SMP'] = 'N/A'
    
    # Save to CSV
    output_filename = 'individual_similarity_scores.csv'
    output_df.to_csv(output_filename, index=False)
    print(f"\n✓ Saved results to: {output_filename}")
    
    # Display summary statistics
    print(f"\nSummary Statistics:")
    print(f"  KMT-PR similarity - Mean: {output_df['KMT-PR similarity score'].mean():.4f}, "
          f"Std: {output_df['KMT-PR similarity score'].std():.4f}")
    print(f"  KMT-Local similarity - Mean: {output_df['KMT-Local similarity score'].mean():.4f}, "
          f"Std: {output_df['KMT-Local similarity score'].std():.4f}")
    print(f"  DPP-PR similarity - Mean: {output_df['DPP-PR similarity score'].mean():.4f}, "
          f"Std: {output_df['DPP-PR similarity score'].std():.4f}")
    print(f"  DPP-Local similarity - Mean: {output_df['DPP-Local similarity score'].mean():.4f}, "
          f"Std: {output_df['DPP-Local similarity score'].std():.4f}")
    
    # Summary of comparisons
    print(f"\nComparison Summary:")
    kmt_pr_higher = (output_df['KMT_PR_higher_than_SMP'] == 'Yes').sum()
    kmt_smp_higher = (output_df['KMT_PR_higher_than_SMP'] == 'No').sum()
    kmt_na = (output_df['KMT_PR_higher_than_SMP'] == 'N/A').sum()
    print(f"  KMT-PR > KMT-SMP: {kmt_pr_higher} legislators")
    print(f"  KMT-SMP > KMT-PR: {kmt_smp_higher} legislators")
    print(f"  KMT comparison N/A: {kmt_na} legislators")
    
    dpp_pr_higher = (output_df['DPP_PR_higher_than_SMP'] == 'Yes').sum()
    dpp_smp_higher = (output_df['DPP_PR_higher_than_SMP'] == 'No').sum()
    dpp_na = (output_df['DPP_PR_higher_than_SMP'] == 'N/A').sum()
    print(f"  DPP-PR > DPP-SMP: {dpp_pr_higher} legislators")
    print(f"  DPP-SMP > DPP-PR: {dpp_smp_higher} legislators")
    print(f"  DPP comparison N/A: {dpp_na} legislators")
    
    # Display first few rows
    print(f"\nFirst 10 rows of results:")
    print(output_df.head(10).to_string(index=False))
    
    print(f"\n{'='*80}")
    print("Analysis Complete!")
    print(f"{'='*80}")

else:
    print("\nERROR: No 3rd Party PR legislators found in any term!")

