#!/usr/bin/env python3
"""
Individual-level pairwise similarity analysis of Taiwan legislative voting data.

This script analyzes whether 3rd Party PR-list legislators vote more similarly
to major-party PR legislators or to major-party local district legislators.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from scipy.stats import ttest_rel
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings('ignore')

# Set style for publication-quality plots
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (14, 10)
plt.rcParams['font.size'] = 11
plt.rcParams['axes.labelsize'] = 12
plt.rcParams['axes.titlesize'] = 14
plt.rcParams['xtick.labelsize'] = 10
plt.rcParams['ytick.labelsize'] = 10

print("="*80)
print("INDIVIDUAL-LEVEL PAIRWISE SIMILARITY ANALYSIS")
print("="*80)

def analyze_term(term):
    """Run complete analysis for a single term."""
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
    
    # Get legislator types and parties for the matrix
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
    # Step 3: Calculate Group-Level Similarity Scores
    # ========================================================================
    print(f"\nStep 3: Calculating group-level similarity scores...")
    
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
    
    # Segment 3rd Party PR by actual party
    third_party_groups = {}
    for third_id in type_6_ids:
        party_code = legislator_parties[third_id]
        if pd.notna(party_code) and party_code not in [1, 2]:  # Exclude KMT and DPP
            if party_code not in third_party_groups:
                third_party_groups[party_code] = []
            third_party_groups[party_code].append(third_id)
    
    print(f"\n  3rd Party PR breakdown by party:")
    for party_code, ids in sorted(third_party_groups.items()):
        print(f"    Party {party_code}: {len(ids)} legislators")
    
    # Calculate similarity scores for each third party separately
    results_list = []
    
    # First, calculate overall (all 3rd parties combined)
    kmt_pr_vs_third_pr = []
    for kmt_id in type_2_ids:
        for third_id in type_6_ids:
            agreement = agreement_matrix[kmt_id, third_id]
            if not np.isnan(agreement):
                kmt_pr_vs_third_pr.append(agreement)
    kmt_pr_third_pr_score = np.mean(kmt_pr_vs_third_pr) if len(kmt_pr_vs_third_pr) > 0 else np.nan
    
    kmt_smp_vs_third_pr = []
    for kmt_id in type_1_ids:
        for third_id in type_6_ids:
            agreement = agreement_matrix[kmt_id, third_id]
            if not np.isnan(agreement):
                kmt_smp_vs_third_pr.append(agreement)
    kmt_smp_third_pr_score = np.mean(kmt_smp_vs_third_pr) if len(kmt_smp_vs_third_pr) > 0 else np.nan
    
    dpp_pr_vs_third_pr = []
    for dpp_id in type_4_ids:
        for third_id in type_6_ids:
            agreement = agreement_matrix[dpp_id, third_id]
            if not np.isnan(agreement):
                dpp_pr_vs_third_pr.append(agreement)
    dpp_pr_third_pr_score = np.mean(dpp_pr_vs_third_pr) if len(dpp_pr_vs_third_pr) > 0 else np.nan
    
    dpp_smp_vs_third_pr = []
    for dpp_id in type_3_ids:
        for third_id in type_6_ids:
            agreement = agreement_matrix[dpp_id, third_id]
            if not np.isnan(agreement):
                dpp_smp_vs_third_pr.append(agreement)
    dpp_smp_third_pr_score = np.mean(dpp_smp_vs_third_pr) if len(dpp_smp_vs_third_pr) > 0 else np.nan
    
    # Add overall results
    results_list.append({
        'term': term,
        'third_party': 'All',
        'KMT_PR_vs_ThirdPR': kmt_pr_third_pr_score,
        'KMT_SMP_vs_ThirdPR': kmt_smp_third_pr_score,
        'DPP_PR_vs_ThirdPR': dpp_pr_third_pr_score,
        'DPP_SMP_vs_ThirdPR': dpp_smp_third_pr_score,
        'KMT_PR_n_pairs': len(kmt_pr_vs_third_pr),
        'KMT_SMP_n_pairs': len(kmt_smp_vs_third_pr),
        'DPP_PR_n_pairs': len(dpp_pr_vs_third_pr),
        'DPP_SMP_n_pairs': len(dpp_smp_vs_third_pr)
    })
    
    # Now calculate for each third party separately
    for party_code, third_party_ids in sorted(third_party_groups.items()):
        if len(third_party_ids) == 0:
            continue
        
        # KMT PR vs this third party
        kmt_pr_vs_party = []
        for kmt_id in type_2_ids:
            for third_id in third_party_ids:
                agreement = agreement_matrix[kmt_id, third_id]
                if not np.isnan(agreement):
                    kmt_pr_vs_party.append(agreement)
        kmt_pr_party_score = np.mean(kmt_pr_vs_party) if len(kmt_pr_vs_party) > 0 else np.nan
        
        # KMT SMP vs this third party
        kmt_smp_vs_party = []
        for kmt_id in type_1_ids:
            for third_id in third_party_ids:
                agreement = agreement_matrix[kmt_id, third_id]
                if not np.isnan(agreement):
                    kmt_smp_vs_party.append(agreement)
        kmt_smp_party_score = np.mean(kmt_smp_vs_party) if len(kmt_smp_vs_party) > 0 else np.nan
        
        # DPP PR vs this third party
        dpp_pr_vs_party = []
        for dpp_id in type_4_ids:
            for third_id in third_party_ids:
                agreement = agreement_matrix[dpp_id, third_id]
                if not np.isnan(agreement):
                    dpp_pr_vs_party.append(agreement)
        dpp_pr_party_score = np.mean(dpp_pr_vs_party) if len(dpp_pr_vs_party) > 0 else np.nan
        
        # DPP SMP vs this third party
        dpp_smp_vs_party = []
        for dpp_id in type_3_ids:
            for third_id in third_party_ids:
                agreement = agreement_matrix[dpp_id, third_id]
                if not np.isnan(agreement):
                    dpp_smp_vs_party.append(agreement)
        dpp_smp_party_score = np.mean(dpp_smp_vs_party) if len(dpp_smp_vs_party) > 0 else np.nan
        
        # Statistical tests for this specific third party
        kmt_test_t = np.nan
        kmt_test_p = np.nan
        kmt_test_sig = False
        if len(kmt_pr_vs_party) > 0 and len(kmt_smp_vs_party) > 0:
            kmt_test_t, kmt_test_p = stats.ttest_ind(kmt_pr_vs_party, kmt_smp_vs_party)
            kmt_test_sig = kmt_test_p < 0.05
        
        dpp_test_t = np.nan
        dpp_test_p = np.nan
        dpp_test_sig = False
        if len(dpp_pr_vs_party) > 0 and len(dpp_smp_vs_party) > 0:
            dpp_test_t, dpp_test_p = stats.ttest_ind(dpp_pr_vs_party, dpp_smp_vs_party)
            dpp_test_sig = dpp_test_p < 0.05
        
        results_list.append({
            'term': term,
            'third_party': f'Party_{party_code}',
            'KMT_PR_vs_ThirdPR': kmt_pr_party_score,
            'KMT_SMP_vs_ThirdPR': kmt_smp_party_score,
            'DPP_PR_vs_ThirdPR': dpp_pr_party_score,
            'DPP_SMP_vs_ThirdPR': dpp_smp_party_score,
            'KMT_PR_n_pairs': len(kmt_pr_vs_party),
            'KMT_SMP_n_pairs': len(kmt_smp_vs_party),
            'DPP_PR_n_pairs': len(dpp_pr_vs_party),
            'DPP_SMP_n_pairs': len(dpp_smp_vs_party),
            'KMT_test_t': kmt_test_t,
            'KMT_test_p': kmt_test_p,
            'KMT_test_significant': kmt_test_sig,
            'DPP_test_t': dpp_test_t,
            'DPP_test_p': dpp_test_p,
            'DPP_test_significant': dpp_test_sig
        })
        
        # Print statistical test results for this party
        print(f"\n  Statistical tests for Party {party_code}:")
        if not np.isnan(kmt_test_p):
            sig_marker = "***" if kmt_test_p < 0.001 else "**" if kmt_test_p < 0.01 else "*" if kmt_test_p < 0.05 else ""
            direction = "PR > SMP" if kmt_pr_party_score > kmt_smp_party_score else "SMP > PR"
            sig_text = f"SIGNIFICANT - {direction}" if kmt_test_sig else "NOT SIGNIFICANT"
            print(f"    KMT: t={kmt_test_t:.4f}, p={kmt_test_p:.6f}{sig_marker} - {sig_text}")
        else:
            print(f"    KMT: Cannot perform test - insufficient data")
        
        if not np.isnan(dpp_test_p):
            sig_marker = "***" if dpp_test_p < 0.001 else "**" if dpp_test_p < 0.01 else "*" if dpp_test_p < 0.05 else ""
            direction = "PR > SMP" if dpp_pr_party_score > dpp_smp_party_score else "SMP > PR"
            sig_text = f"SIGNIFICANT - {direction}" if dpp_test_sig else "NOT SIGNIFICANT"
            print(f"    DPP: t={dpp_test_t:.4f}, p={dpp_test_p:.6f}{sig_marker} - {sig_text}")
        else:
            print(f"    DPP: Cannot perform test - insufficient data")
        
        print(f"\n  Party {party_code} similarity scores:")
        print(f"    KMT PR vs Party {party_code}:     {kmt_pr_party_score:.4f} (n={len(kmt_pr_vs_party)} pairs)")
        print(f"    KMT SMP vs Party {party_code}:   {kmt_smp_party_score:.4f} (n={len(kmt_smp_vs_party)} pairs)")
        print(f"    DPP PR vs Party {party_code}:    {dpp_pr_party_score:.4f} (n={len(dpp_pr_vs_party)} pairs)")
        print(f"    DPP SMP vs Party {party_code}:   {dpp_smp_party_score:.4f} (n={len(dpp_smp_vs_party)} pairs)")
    
    print(f"\n  Overall similarity scores (all 3rd parties combined):")
    print(f"    KMT PR vs 3rd Party PR:     {kmt_pr_third_pr_score:.4f} (n={len(kmt_pr_vs_third_pr)} pairs)")
    print(f"    KMT SMP vs 3rd Party PR:   {kmt_smp_third_pr_score:.4f} (n={len(kmt_smp_vs_third_pr)} pairs)")
    print(f"    DPP PR vs 3rd Party PR:    {dpp_pr_third_pr_score:.4f} (n={len(dpp_pr_vs_third_pr)} pairs)")
    print(f"    DPP SMP vs 3rd Party PR:   {dpp_smp_third_pr_score:.4f} (n={len(dpp_smp_vs_third_pr)} pairs)")
    
    # ========================================================================
    # Step 4: Statistical Testing
    # ========================================================================
    print(f"\nStep 4: Statistical testing (independent samples t-tests)...")
    
    # Initialize test variables
    t_stat1, p_val1 = np.nan, np.nan
    t_stat2, p_val2 = np.nan, np.nan
    
    # Test 1: KMT PR vs 3rd Party PR vs KMT SMP vs 3rd Party PR (overall)
    if len(kmt_pr_vs_third_pr) > 0 and len(kmt_smp_vs_third_pr) > 0:
        t_stat1, p_val1 = stats.ttest_ind(kmt_pr_vs_third_pr, kmt_smp_vs_third_pr)
        print(f"\n  Test 1 (Overall): KMT PR vs 3rd Party PR vs KMT SMP vs 3rd Party PR")
        print(f"    KMT PR vs 3rd Party PR: {kmt_pr_third_pr_score:.4f} (n={len(kmt_pr_vs_third_pr)})")
        print(f"    KMT SMP vs 3rd Party PR: {kmt_smp_third_pr_score:.4f} (n={len(kmt_smp_vs_third_pr)})")
        print(f"    Difference: {kmt_pr_third_pr_score - kmt_smp_third_pr_score:.4f}")
        print(f"    t-statistic: {t_stat1:.4f}")
        print(f"    p-value: {p_val1:.6f}")
        if p_val1 < 0.05:
            direction = "PR > SMP" if kmt_pr_third_pr_score > kmt_smp_third_pr_score else "SMP > PR"
            print(f"    Result: SIGNIFICANT - {direction}")
        else:
            print(f"    Result: NOT SIGNIFICANT")
    else:
        print(f"\n  Test 1 (Overall): KMT PR vs 3rd Party PR vs KMT SMP vs 3rd Party PR")
        print(f"    Cannot perform test - insufficient data")
    
    # Test 2: DPP PR vs 3rd Party PR vs DPP SMP vs 3rd Party PR (overall)
    if len(dpp_pr_vs_third_pr) > 0 and len(dpp_smp_vs_third_pr) > 0:
        t_stat2, p_val2 = stats.ttest_ind(dpp_pr_vs_third_pr, dpp_smp_vs_third_pr)
        print(f"\n  Test 2 (Overall): DPP PR vs 3rd Party PR vs DPP SMP vs 3rd Party PR")
        print(f"    DPP PR vs 3rd Party PR: {dpp_pr_third_pr_score:.4f} (n={len(dpp_pr_vs_third_pr)})")
        print(f"    DPP SMP vs 3rd Party PR: {dpp_smp_third_pr_score:.4f} (n={len(dpp_smp_vs_third_pr)})")
        print(f"    Difference: {dpp_pr_third_pr_score - dpp_smp_third_pr_score:.4f}")
        print(f"    t-statistic: {t_stat2:.4f}")
        print(f"    p-value: {p_val2:.6f}")
        if p_val2 < 0.05:
            direction = "PR > SMP" if dpp_pr_third_pr_score > dpp_smp_third_pr_score else "SMP > PR"
            print(f"    Result: SIGNIFICANT - {direction}")
        else:
            print(f"    Result: NOT SIGNIFICANT")
    else:
        print(f"\n  Test 2 (Overall): DPP PR vs 3rd Party PR vs DPP SMP vs 3rd Party PR")
        print(f"    Cannot perform test - insufficient data")
    
    # Add statistical test results to overall "All" row (after tests are performed)
    for i, row in enumerate(results_list):
        if row['third_party'] == 'All':
            results_list[i]['KMT_test_t'] = t_stat1 if not np.isnan(t_stat1) else np.nan
            results_list[i]['KMT_test_p'] = p_val1 if not np.isnan(p_val1) else np.nan
            results_list[i]['KMT_test_significant'] = (not np.isnan(p_val1)) and (p_val1 < 0.05)
            results_list[i]['DPP_test_t'] = t_stat2 if not np.isnan(t_stat2) else np.nan
            results_list[i]['DPP_test_p'] = p_val2 if not np.isnan(p_val2) else np.nan
            results_list[i]['DPP_test_significant'] = (not np.isnan(p_val2)) and (p_val2 < 0.05)
            break
    
    # Create results dataframe (one row per term per third party)
    results_df = pd.DataFrame(results_list)
    
    # Store individual pairwise agreements for later use (overall and per-party)
    pairwise_data = {
        'kmt_pr_vs_third_pr': kmt_pr_vs_third_pr,
        'kmt_smp_vs_third_pr': kmt_smp_vs_third_pr,
        'dpp_pr_vs_third_pr': dpp_pr_vs_third_pr,
        'dpp_smp_vs_third_pr': dpp_smp_vs_third_pr,
        'test1_t': t_stat1,
        'test1_p': p_val1,
        'test2_t': t_stat2,
        'test2_p': p_val2,
        'per_party_agreements': {}  # Store agreements for each third party
    }
    
    # Store pairwise agreements for each third party
    for party_code, third_party_ids in sorted(third_party_groups.items()):
        if len(third_party_ids) == 0:
            continue
        
        # Collect agreements for this party
        kmt_pr_vs_party = []
        for kmt_id in type_2_ids:
            for third_id in third_party_ids:
                agreement = agreement_matrix[kmt_id, third_id]
                if not np.isnan(agreement):
                    kmt_pr_vs_party.append(agreement)
        
        kmt_smp_vs_party = []
        for kmt_id in type_1_ids:
            for third_id in third_party_ids:
                agreement = agreement_matrix[kmt_id, third_id]
                if not np.isnan(agreement):
                    kmt_smp_vs_party.append(agreement)
        
        dpp_pr_vs_party = []
        for dpp_id in type_4_ids:
            for third_id in third_party_ids:
                agreement = agreement_matrix[dpp_id, third_id]
                if not np.isnan(agreement):
                    dpp_pr_vs_party.append(agreement)
        
        dpp_smp_vs_party = []
        for dpp_id in type_3_ids:
            for third_id in third_party_ids:
                agreement = agreement_matrix[dpp_id, third_id]
                if not np.isnan(agreement):
                    dpp_smp_vs_party.append(agreement)
        
        pairwise_data['per_party_agreements'][party_code] = {
            'kmt_pr': kmt_pr_vs_party,
            'kmt_smp': kmt_smp_vs_party,
            'dpp_pr': dpp_pr_vs_party,
            'dpp_smp': dpp_smp_vs_party
        }
    
    return results_df, agreement_matrix, legislator_types, vote_matrix, legislator_info, pairwise_data

# ============================================================================
# Main Analysis
# ============================================================================

all_results = {}
all_agreement_matrices = {}
all_legislator_types = {}
all_vote_matrices = {}
all_legislator_infos = {}
all_pairwise_data = {}

for term in [6, 7, 8]:
    result = analyze_term(term)
    if result is not None:
        results_df, agreement_matrix, legislator_types, vote_matrix, legislator_info, pairwise_data = result
        all_results[term] = results_df
        all_agreement_matrices[term] = agreement_matrix
        all_legislator_types[term] = legislator_types
        all_vote_matrices[term] = vote_matrix
        all_legislator_infos[term] = legislator_info
        all_pairwise_data[term] = pairwise_data

# Combine all terms
if len(all_results) > 0:
    combined_results = pd.concat(all_results.values(), ignore_index=True)
    
    print(f"\n{'='*80}")
    print("COMBINED ANALYSIS ACROSS ALL TERMS")
    print(f"{'='*80}")
    
    print(f"\nGroup-level similarity scores by term and third party:")
    print(combined_results[['term', 'third_party', 'KMT_PR_vs_ThirdPR', 'KMT_SMP_vs_ThirdPR', 
                            'DPP_PR_vs_ThirdPR', 'DPP_SMP_vs_ThirdPR']].to_string(index=False))
    
    # Show summary by third party
    print(f"\nSummary by Third Party (across all terms):")
    for third_party in sorted(combined_results['third_party'].unique()):
        party_data = combined_results[combined_results['third_party'] == third_party]
        if len(party_data) > 0:
            print(f"\n  {third_party}:")
            print(f"    KMT PR vs {third_party}:     {party_data['KMT_PR_vs_ThirdPR'].mean():.4f} (avg across terms)")
            print(f"    KMT SMP vs {third_party}:   {party_data['KMT_SMP_vs_ThirdPR'].mean():.4f} (avg across terms)")
            print(f"    DPP PR vs {third_party}:    {party_data['DPP_PR_vs_ThirdPR'].mean():.4f} (avg across terms)")
            print(f"    DPP SMP vs {third_party}:   {party_data['DPP_SMP_vs_ThirdPR'].mean():.4f} (avg across terms)")
            
            # Show significance results
            if 'KMT_test_significant' in party_data.columns:
                kmt_sig_count = party_data['KMT_test_significant'].sum()
                kmt_total = party_data['KMT_test_significant'].notna().sum()
                dpp_sig_count = party_data['DPP_test_significant'].sum()
                dpp_total = party_data['DPP_test_significant'].notna().sum()
                
                if kmt_total > 0:
                    print(f"    KMT PR vs SMP: Significant in {kmt_sig_count}/{kmt_total} terms")
                if dpp_total > 0:
                    print(f"    DPP PR vs SMP: Significant in {dpp_sig_count}/{dpp_total} terms")
    
    # ========================================================================
    # Aggregated Statistical Tests by Third Party (across all terms)
    # ========================================================================
    print(f"\n{'='*80}")
    print("AGGREGATED STATISTICAL TESTS BY THIRD PARTY (ACROSS ALL TERMS)")
    print(f"{'='*80}")
    
    # Collect all party codes that appear across terms
    all_party_codes = set()
    for term in all_pairwise_data.keys():
        if 'per_party_agreements' in all_pairwise_data[term]:
            all_party_codes.update(all_pairwise_data[term]['per_party_agreements'].keys())
    
    aggregated_tests = {}
    
    for party_code in sorted(all_party_codes):
        # Pool agreements across all terms for this party
        pooled_kmt_pr = []
        pooled_kmt_smp = []
        pooled_dpp_pr = []
        pooled_dpp_smp = []
        
        for term in all_pairwise_data.keys():
            if 'per_party_agreements' in all_pairwise_data[term]:
                if party_code in all_pairwise_data[term]['per_party_agreements']:
                    party_data = all_pairwise_data[term]['per_party_agreements'][party_code]
                    pooled_kmt_pr.extend(party_data.get('kmt_pr', []))
                    pooled_kmt_smp.extend(party_data.get('kmt_smp', []))
                    pooled_dpp_pr.extend(party_data.get('dpp_pr', []))
                    pooled_dpp_smp.extend(party_data.get('dpp_smp', []))
        
        # Perform statistical tests on pooled data
        kmt_test_t = np.nan
        kmt_test_p = np.nan
        kmt_test_sig = False
        kmt_pr_mean = np.nan
        kmt_smp_mean = np.nan
        
        if len(pooled_kmt_pr) > 0 and len(pooled_kmt_smp) > 0:
            kmt_test_t, kmt_test_p = stats.ttest_ind(pooled_kmt_pr, pooled_kmt_smp)
            kmt_test_sig = kmt_test_p < 0.05
            kmt_pr_mean = np.mean(pooled_kmt_pr)
            kmt_smp_mean = np.mean(pooled_kmt_smp)
        
        dpp_test_t = np.nan
        dpp_test_p = np.nan
        dpp_test_sig = False
        dpp_pr_mean = np.nan
        dpp_smp_mean = np.nan
        
        if len(pooled_dpp_pr) > 0 and len(pooled_dpp_smp) > 0:
            dpp_test_t, dpp_test_p = stats.ttest_ind(pooled_dpp_pr, pooled_dpp_smp)
            dpp_test_sig = dpp_test_p < 0.05
            dpp_pr_mean = np.mean(pooled_dpp_pr)
            dpp_smp_mean = np.mean(pooled_dpp_smp)
        
        aggregated_tests[party_code] = {
            'kmt_test_t': kmt_test_t,
            'kmt_test_p': kmt_test_p,
            'kmt_test_sig': kmt_test_sig,
            'kmt_pr_mean': kmt_pr_mean,
            'kmt_smp_mean': kmt_smp_mean,
            'kmt_pr_n': len(pooled_kmt_pr),
            'kmt_smp_n': len(pooled_kmt_smp),
            'dpp_test_t': dpp_test_t,
            'dpp_test_p': dpp_test_p,
            'dpp_test_sig': dpp_test_sig,
            'dpp_pr_mean': dpp_pr_mean,
            'dpp_smp_mean': dpp_smp_mean,
            'dpp_pr_n': len(pooled_dpp_pr),
            'dpp_smp_n': len(pooled_dpp_smp)
        }
        
        print(f"\nParty {party_code} (aggregated across all terms):")
        if not np.isnan(kmt_test_p):
            sig_marker = "***" if kmt_test_p < 0.001 else "**" if kmt_test_p < 0.01 else "*" if kmt_test_p < 0.05 else ""
            direction = "PR > SMP" if kmt_pr_mean > kmt_smp_mean else "SMP > PR"
            sig_text = f"SIGNIFICANT - {direction}" if kmt_test_sig else "NOT SIGNIFICANT"
            print(f"  KMT: PR={kmt_pr_mean:.4f} (n={len(pooled_kmt_pr)}), SMP={kmt_smp_mean:.4f} (n={len(pooled_kmt_smp)})")
            print(f"       t={kmt_test_t:.4f}, p={kmt_test_p:.6f}{sig_marker} - {sig_text}")
        else:
            print(f"  KMT: Cannot perform test - insufficient data")
        
        if not np.isnan(dpp_test_p):
            sig_marker = "***" if dpp_test_p < 0.001 else "**" if dpp_test_p < 0.01 else "*" if dpp_test_p < 0.05 else ""
            direction = "PR > SMP" if dpp_pr_mean > dpp_smp_mean else "SMP > PR"
            sig_text = f"SIGNIFICANT - {direction}" if dpp_test_sig else "NOT SIGNIFICANT"
            print(f"  DPP: PR={dpp_pr_mean:.4f} (n={len(pooled_dpp_pr)}), SMP={dpp_smp_mean:.4f} (n={len(pooled_dpp_smp)})")
            print(f"       t={dpp_test_t:.4f}, p={dpp_test_p:.6f}{sig_marker} - {sig_text}")
        else:
            print(f"  DPP: Cannot perform test - insufficient data")
    
    # Show detailed aggregated results for each party (similar to Party 4.0)
    print(f"\n{'='*80}")
    print("DETAILED AGGREGATED RESULTS BY THIRD PARTY (ACROSS ALL TERMS)")
    print(f"{'='*80}")
    
    for party_code in sorted(aggregated_tests.keys()):
        party_data = aggregated_tests[party_code]
        print(f"\n{'='*80}")
        print(f"PARTY {party_code} AGGREGATED RESULTS (ACROSS ALL TERMS)")
        print(f"{'='*80}")
        
        print(f"\nKMT Comparison:")
        print(f"  KMT PR vs Party {party_code}: {party_data['kmt_pr_mean']:.4f} (n={party_data['kmt_pr_n']} pairs)")
        print(f"  KMT SMP vs Party {party_code}: {party_data['kmt_smp_mean']:.4f} (n={party_data['kmt_smp_n']} pairs)")
        print(f"  Difference: {party_data['kmt_pr_mean'] - party_data['kmt_smp_mean']:.4f}")
        if not np.isnan(party_data['kmt_test_p']):
            sig_marker = "***" if party_data['kmt_test_p'] < 0.001 else "**" if party_data['kmt_test_p'] < 0.01 else "*" if party_data['kmt_test_p'] < 0.05 else ""
            direction = "PR > SMP" if party_data['kmt_pr_mean'] > party_data['kmt_smp_mean'] else "SMP > PR"
            sig_text = f"SIGNIFICANT - {direction}" if party_data['kmt_test_sig'] else "NOT SIGNIFICANT"
            print(f"  t={party_data['kmt_test_t']:.4f}, p={party_data['kmt_test_p']:.6f}{sig_marker} - {sig_text}")
        else:
            print(f"  Cannot perform test - insufficient data")
        
        print(f"\nDPP Comparison:")
        print(f"  DPP PR vs Party {party_code}: {party_data['dpp_pr_mean']:.4f} (n={party_data['dpp_pr_n']} pairs)")
        print(f"  DPP SMP vs Party {party_code}: {party_data['dpp_smp_mean']:.4f} (n={party_data['dpp_smp_n']} pairs)")
        print(f"  Difference: {party_data['dpp_pr_mean'] - party_data['dpp_smp_mean']:.4f}")
        if not np.isnan(party_data['dpp_test_p']):
            sig_marker = "***" if party_data['dpp_test_p'] < 0.001 else "**" if party_data['dpp_test_p'] < 0.01 else "*" if party_data['dpp_test_p'] < 0.05 else ""
            direction = "PR > SMP" if party_data['dpp_pr_mean'] > party_data['dpp_smp_mean'] else "SMP > PR"
            sig_text = f"SIGNIFICANT - {direction}" if party_data['dpp_test_sig'] else "NOT SIGNIFICANT"
            print(f"  t={party_data['dpp_test_t']:.4f}, p={party_data['dpp_test_p']:.6f}{sig_marker} - {sig_text}")
        else:
            print(f"  Cannot perform test - insufficient data")
    
    # Combined statistical tests - pool all pairwise agreements across terms (overall, all parties combined)
    print(f"\nCombined Statistical Tests (pooling all terms):")
    
    # Pool all pairwise agreements for KMT
    all_kmt_pr_pairs = []
    all_kmt_smp_pairs = []
    for term in all_pairwise_data.keys():
        all_kmt_pr_pairs.extend(all_pairwise_data[term]['kmt_pr_vs_third_pr'])
        all_kmt_smp_pairs.extend(all_pairwise_data[term]['kmt_smp_vs_third_pr'])
    
    if len(all_kmt_pr_pairs) > 0 and len(all_kmt_smp_pairs) > 0:
        t_stat1, p_val1 = stats.ttest_ind(all_kmt_pr_pairs, all_kmt_smp_pairs)
        print(f"\n  Test 1: KMT PR vs 3rd Party PR vs KMT SMP vs 3rd Party PR")
        print(f"    KMT PR vs 3rd Party PR: {np.mean(all_kmt_pr_pairs):.4f} (n={len(all_kmt_pr_pairs)} pairs)")
        print(f"    KMT SMP vs 3rd Party PR: {np.mean(all_kmt_smp_pairs):.4f} (n={len(all_kmt_smp_pairs)} pairs)")
        print(f"    Difference: {np.mean(all_kmt_pr_pairs) - np.mean(all_kmt_smp_pairs):.4f}")
        print(f"    t-statistic: {t_stat1:.4f}, p-value: {p_val1:.6f}")
    else:
        t_stat1, p_val1 = np.nan, np.nan
    
    # Pool all pairwise agreements for DPP
    all_dpp_pr_pairs = []
    all_dpp_smp_pairs = []
    for term in all_pairwise_data.keys():
        all_dpp_pr_pairs.extend(all_pairwise_data[term]['dpp_pr_vs_third_pr'])
        all_dpp_smp_pairs.extend(all_pairwise_data[term]['dpp_smp_vs_third_pr'])
    
    if len(all_dpp_pr_pairs) > 0 and len(all_dpp_smp_pairs) > 0:
        t_stat2, p_val2 = stats.ttest_ind(all_dpp_pr_pairs, all_dpp_smp_pairs)
        print(f"\n  Test 2: DPP PR vs 3rd Party PR vs DPP SMP vs 3rd Party PR")
        print(f"    DPP PR vs 3rd Party PR: {np.mean(all_dpp_pr_pairs):.4f} (n={len(all_dpp_pr_pairs)} pairs)")
        print(f"    DPP SMP vs 3rd Party PR: {np.mean(all_dpp_smp_pairs):.4f} (n={len(all_dpp_smp_pairs)} pairs)")
        print(f"    Difference: {np.mean(all_dpp_pr_pairs) - np.mean(all_dpp_smp_pairs):.4f}")
        print(f"    t-statistic: {t_stat2:.4f}, p-value: {p_val2:.6f}")
    else:
        t_stat2, p_val2 = np.nan, np.nan
    
    # ========================================================================
    # Step 5: Visualizations
    # ========================================================================
    print(f"\n{'='*80}")
    print("Step 5: Creating visualizations...")
    print(f"{'='*80}")
    
    # Visualization 1: Heatmap of group-level similarity scores by term
    fig1, ax = plt.subplots(figsize=(10, 6))
    
    heatmap_data = combined_results[['KMT_PR_vs_ThirdPR', 'KMT_SMP_vs_ThirdPR', 
                                      'DPP_PR_vs_ThirdPR', 'DPP_SMP_vs_ThirdPR']].T
    heatmap_data.columns = [f"Term {t}" for t in combined_results['term']]
    heatmap_data.index = ['KMT PR vs 3rd PR', 'KMT SMP vs 3rd PR', 
                          'DPP PR vs 3rd PR', 'DPP SMP vs 3rd PR']
    
    sns.heatmap(heatmap_data, annot=True, fmt='.3f', cmap='RdYlGn', vmin=0, vmax=1,
               cbar_kws={'label': 'Agreement Rate'}, ax=ax,
               linewidths=0.5, linecolor='gray')
    ax.set_title('Group-Level Similarity Scores: Major Party Groups vs 3rd Party PR', 
                fontsize=14, fontweight='bold')
    ax.set_xlabel('Legislative Term', fontsize=12, fontweight='bold')
    ax.set_ylabel('Comparison Group', fontsize=12, fontweight='bold')
    
    plt.tight_layout()
    plt.savefig('pairwise_similarity_heatmap.png', dpi=300, bbox_inches='tight')
    print(f"  ✓ Saved: pairwise_similarity_heatmap.png")
    plt.close()
    
    # Visualization 2: Box plot of individual pairwise agreements
    fig2, ax = plt.subplots(figsize=(12, 8))
    
    # Prepare data for box plot from individual pairwise agreements
    box_data = []
    for term in all_pairwise_data.keys():
        for val in all_pairwise_data[term]['kmt_pr_vs_third_pr']:
            box_data.append({'Group': 'KMT PR', 'Similarity': val, 'Term': term})
        for val in all_pairwise_data[term]['kmt_smp_vs_third_pr']:
            box_data.append({'Group': 'KMT SMP', 'Similarity': val, 'Term': term})
        for val in all_pairwise_data[term]['dpp_pr_vs_third_pr']:
            box_data.append({'Group': 'DPP PR', 'Similarity': val, 'Term': term})
        for val in all_pairwise_data[term]['dpp_smp_vs_third_pr']:
            box_data.append({'Group': 'DPP SMP', 'Similarity': val, 'Term': term})
    
    box_df = pd.DataFrame(box_data)
    box_df = box_df.dropna()
    
    sns.boxplot(data=box_df, x='Group', y='Similarity', hue='Term', ax=ax, palette='Set2')
    ax.set_title('Distribution of Pairwise Agreement Rates: Major Party Groups vs 3rd Party PR', 
                fontsize=14, fontweight='bold')
    ax.set_xlabel('Target Group', fontsize=12, fontweight='bold')
    ax.set_ylabel('Agreement Rate', fontsize=12, fontweight='bold')
    ax.legend(title='Term', fontsize=10)
    ax.grid(axis='y', alpha=0.3, linestyle='--')
    
    plt.tight_layout()
    plt.savefig('pairwise_similarity_boxplot.png', dpi=300, bbox_inches='tight')
    print(f"  ✓ Saved: pairwise_similarity_boxplot.png")
    plt.close()
    
    # Visualization 3: Bar chart - PR vs SMP comparison by term
    fig3, ax = plt.subplots(figsize=(12, 8))
    
    x_pos = np.arange(len(combined_results))
    width = 0.2
    
    # KMT bars
    ax.bar(x_pos - 1.5*width, combined_results['KMT_PR_vs_ThirdPR'], width, 
           label='KMT PR vs 3rd PR', color='#1f77b4', alpha=0.8)
    ax.bar(x_pos - 0.5*width, combined_results['KMT_SMP_vs_ThirdPR'], width, 
           label='KMT SMP vs 3rd PR', color='#ff7f0e', alpha=0.8)
    
    # DPP bars
    ax.bar(x_pos + 0.5*width, combined_results['DPP_PR_vs_ThirdPR'], width, 
           label='DPP PR vs 3rd PR', color='#2ca02c', alpha=0.8)
    ax.bar(x_pos + 1.5*width, combined_results['DPP_SMP_vs_ThirdPR'], width, 
           label='DPP SMP vs 3rd PR', color='#d62728', alpha=0.8)
    
    ax.set_xlabel('Legislative Term', fontsize=12, fontweight='bold')
    ax.set_ylabel('Average Agreement Rate', fontsize=12, fontweight='bold')
    ax.set_title('Group-Level Similarity Scores: PR vs SMP Comparison by Term', 
                fontsize=14, fontweight='bold')
    ax.set_xticks(x_pos)
    ax.set_xticklabels([f"Term {t}" for t in combined_results['term']])
    ax.legend(fontsize=10, loc='best')
    ax.grid(axis='y', alpha=0.3, linestyle='--')
    ax.axhline(y=0.5, color='gray', linestyle='--', alpha=0.5)
    
    plt.tight_layout()
    plt.savefig('pairwise_similarity_barchart.png', dpi=300, bbox_inches='tight')
    print(f"  ✓ Saved: pairwise_similarity_barchart.png")
    plt.close()
    
    # Visualization 4: Full similarity matrix heatmap (for largest term with data)
    available_terms = [t for t in [6, 7, 8] if t in all_agreement_matrices]
    if available_terms:
        largest_term = max(available_terms, key=lambda k: all_agreement_matrices[k].shape[0])
        agreement_matrix = all_agreement_matrices[largest_term]
        legislator_types = all_legislator_types[largest_term]
        
        # Sort legislators by type
        # New coding: 1=KMT-SMP, 2=KMT-PR, 3=DPP-SMP, 4=DPP-PR, 6=3rd Party-PR
        type_order = [1, 2, 3, 4, 6]  # KMT SMP, KMT PR, DPP SMP, DPP PR, 3rd Party PR
        sorted_indices = []
        type_labels = []
        for leg_type in type_order:
            type_ids = legislator_types[legislator_types == leg_type].index.tolist()
            sorted_indices.extend(type_ids)
            type_labels.extend([f'Type {leg_type}'] * len(type_ids))
        
        sorted_matrix = agreement_matrix[np.ix_(sorted_indices, sorted_indices)]
        
        fig4, ax = plt.subplots(figsize=(14, 12))
        
        im = ax.imshow(sorted_matrix, cmap='RdYlGn', vmin=0, vmax=1, aspect='auto')
        
        # Add group boundaries
        boundaries = []
        current_type = None
        for i, idx in enumerate(sorted_indices):
            leg_type = legislator_types[idx]
            if leg_type != current_type:
                if current_type is not None:
                    boundaries.append(i)
                current_type = leg_type
        
        for b in boundaries:
            ax.axhline(y=b-0.5, color='black', linewidth=2)
            ax.axvline(x=b-0.5, color='black', linewidth=2)
        
        # Add colorbar
        cbar = plt.colorbar(im, ax=ax)
        cbar.set_label('Agreement Rate', fontsize=12, fontweight='bold')
        
        # Add type labels
        type_names = {1: 'KMT SMP', 2: 'KMT PR', 3: 'DPP SMP', 4: 'DPP PR', 6: '3rd Party PR'}
        label_positions = []
        current_type = None
        for i, idx in enumerate(sorted_indices):
            leg_type = legislator_types[idx]
            if leg_type != current_type:
                label_positions.append(i)
                current_type = leg_type
        
        for i, pos in enumerate(label_positions):
            if i < len(label_positions) - 1:
                mid = (pos + label_positions[i+1]) / 2
            else:
                mid = (pos + len(sorted_indices)) / 2
            leg_type = legislator_types[sorted_indices[pos]]
            ax.text(-len(sorted_indices)*0.05, mid, type_names[leg_type], 
                   rotation=90, ha='center', va='center', fontsize=10, fontweight='bold')
            ax.text(mid, -len(sorted_indices)*0.05, type_names[leg_type], 
                   ha='center', va='top', fontsize=10, fontweight='bold')
        
        ax.set_title(f'Full Pairwise Agreement Matrix - Term {largest_term}\n(Ordered by Legislator Type)', 
                    fontsize=14, fontweight='bold', pad=20)
        ax.set_xlabel('Legislator', fontsize=12, fontweight='bold')
        ax.set_ylabel('Legislator', fontsize=12, fontweight='bold')
        
        plt.tight_layout()
        plt.savefig('pairwise_similarity_full_matrix.png', dpi=300, bbox_inches='tight')
        print(f"  ✓ Saved: pairwise_similarity_full_matrix.png")
        plt.close()
    
    # Visualization 5: PCA plot
    available_terms = [t for t in [6, 7, 8] if t in all_vote_matrices]
    if available_terms:
        largest_term = max(available_terms, key=lambda k: all_vote_matrices[k].shape[0])
        vote_matrix = all_vote_matrices[largest_term]
        legislator_types = all_legislator_types[largest_term]
        
        # Remove rows/columns with too many missing values
        vote_matrix_clean = vote_matrix.dropna(axis=0, thresh=len(vote_matrix.columns) * 0.5)
        vote_matrix_clean = vote_matrix_clean.dropna(axis=1, thresh=len(vote_matrix_clean) * 0.5)
        
        if len(vote_matrix_clean) > 0 and len(vote_matrix_clean.columns) > 0:
            # Fill remaining NaN with column mean
            vote_matrix_clean = vote_matrix_clean.fillna(vote_matrix_clean.mean())
            
            # Standardize
            scaler = StandardScaler()
            vote_matrix_scaled = scaler.fit_transform(vote_matrix_clean)
            
            # PCA
            pca = PCA(n_components=2)
            pca_result = pca.fit_transform(vote_matrix_scaled)
            
            # Get types for remaining legislators
            remaining_ids = vote_matrix_clean.index
            remaining_types = legislator_types[remaining_ids]
            
            fig5, ax = plt.subplots(figsize=(12, 10))
            
            type_colors = {1: '#1f77b4', 2: '#ff7f0e', 3: '#2ca02c', 4: '#d62728', 6: '#9467bd'}
            type_names = {1: 'KMT SMP', 2: 'KMT PR', 3: 'DPP SMP', 4: 'DPP PR', 6: '3rd Party PR'}
            
            for leg_type in [1, 2, 3, 4, 6]:
                mask = remaining_types == leg_type
                if mask.sum() > 0:
                    ax.scatter(pca_result[mask, 0], pca_result[mask, 1], 
                              c=type_colors[leg_type], label=type_names[leg_type], 
                              alpha=0.6, s=100, edgecolors='black', linewidth=0.5)
            
            ax.set_xlabel(f'PC1 ({pca.explained_variance_ratio_[0]*100:.1f}% variance)', 
                         fontsize=12, fontweight='bold')
            ax.set_ylabel(f'PC2 ({pca.explained_variance_ratio_[1]*100:.1f}% variance)', 
                         fontsize=12, fontweight='bold')
            ax.set_title(f'PCA Visualization of Voting Patterns - Term {largest_term}\n(Colored by Legislator Type)', 
                        fontsize=14, fontweight='bold', pad=20)
            ax.legend(fontsize=11, loc='best')
            ax.grid(alpha=0.3, linestyle='--')
            
            plt.tight_layout()
            plt.savefig('pairwise_similarity_pca.png', dpi=300, bbox_inches='tight')
            print(f"  ✓ Saved: pairwise_similarity_pca.png")
            plt.close()
    
    # ========================================================================
    # Step 6: Summary Output
    # ========================================================================
    print(f"\n{'='*80}")
    print("FINAL SUMMARY")
    print(f"{'='*80}")
    
    print(f"\nAverage Similarity Scores (all terms combined):")
    print(f"  KMT PR vs 3rd Party PR:      {combined_results['KMT_PR_vs_ThirdPR'].mean():.4f}")
    print(f"  KMT SMP vs 3rd Party PR:     {combined_results['KMT_SMP_vs_ThirdPR'].mean():.4f}")
    print(f"  DPP PR vs 3rd Party PR:      {combined_results['DPP_PR_vs_ThirdPR'].mean():.4f}")
    print(f"  DPP SMP vs 3rd Party PR:     {combined_results['DPP_SMP_vs_ThirdPR'].mean():.4f}")
    
    print(f"\nStatistical Test Results (pooled across all terms):")
    if not np.isnan(p_val1):
        print(f"  1. KMT PR vs 3rd Party PR vs KMT SMP vs 3rd Party PR:")
        print(f"     t={t_stat1:.4f}, p={p_val1:.6f}", end="")
        if p_val1 < 0.05:
            direction = "PR > SMP" if np.mean(all_kmt_pr_pairs) > np.mean(all_kmt_smp_pairs) else "SMP > PR"
            print(f" - SIGNIFICANT ({direction})")
        else:
            print(f" - NOT SIGNIFICANT")
    
    if not np.isnan(p_val2):
        print(f"  2. DPP PR vs 3rd Party PR vs DPP SMP vs 3rd Party PR:")
        print(f"     t={t_stat2:.4f}, p={p_val2:.6f}", end="")
        if p_val2 < 0.05:
            direction = "PR > SMP" if np.mean(all_dpp_pr_pairs) > np.mean(all_dpp_smp_pairs) else "SMP > PR"
            print(f" - SIGNIFICANT ({direction})")
        else:
            print(f" - NOT SIGNIFICANT")
    
    print(f"\n{'='*80}")
    print("CONCLUSION")
    print(f"{'='*80}")
    
    print(f"\nKey Finding:")
    if not np.isnan(p_val2):
        if p_val2 < 0.05 and np.mean(all_dpp_pr_pairs) > np.mean(all_dpp_smp_pairs):
            print("  • DPP: Significant evidence that 3rd Party PR aligns more with DPP PR than DPP SMP")
        elif p_val2 < 0.05:
            print("  • DPP: Significant evidence that 3rd Party PR aligns more with DPP SMP than DPP PR")
        else:
            print("  • DPP: No significant difference between PR and SMP alignment")
    
    if not np.isnan(p_val1):
        if p_val1 < 0.05 and np.mean(all_kmt_pr_pairs) > np.mean(all_kmt_smp_pairs):
            print("  • KMT: Significant evidence that 3rd Party PR aligns more with KMT PR than KMT SMP")
        elif p_val1 < 0.05:
            print("  • KMT: Significant evidence that 3rd Party PR aligns more with KMT SMP than KMT PR")
        else:
            print("  • KMT: No significant difference between PR and SMP alignment")
    
    # Overall hypothesis
    if not np.isnan(p_val1) and not np.isnan(p_val2):
        if (p_val1 < 0.05 and np.mean(all_kmt_pr_pairs) > np.mean(all_kmt_smp_pairs)) or \
           (p_val2 < 0.05 and np.mean(all_dpp_pr_pairs) > np.mean(all_dpp_smp_pairs)):
            print("\n✓ HYPOTHESIS SUPPORTED: 3rd Party PR legislators vote more similarly")
            print("  to major-party PR legislators than to major-party SMP legislators.")
        else:
            print("\n✗ HYPOTHESIS NOT SUPPORTED: No consistent evidence that 3rd Party PR")
            print("  aligns more with major-party PR than with major-party SMP legislators.")
    
    print(f"\n{'='*80}")
    print("Analysis Complete!")
    print(f"{'='*80}")
    print(f"\nOutput files saved:")
    print(f"  - pairwise_similarity_heatmap.png")
    print(f"  - pairwise_similarity_boxplot.png")
    print(f"  - pairwise_similarity_barchart.png")
    print(f"  - pairwise_similarity_full_matrix.png")
    print(f"  - pairwise_similarity_pca.png")

else:
    print("\nERROR: No 3rd Party PR legislators found in any term!")

