# training/feature_selection.py ----v2 (new version)
def select_features(df):
    
    
    y = df['Family']
    
  
    columns_to_drop = ['Family', 'Benign'] 
    
    # Filter the list to only include columns that are actually present in the DataFrame
    drop_cols = [col for col in columns_to_drop if col in df.columns]
    
    # Drop the specified columns to get the final feature set (X)
    X = df.drop(columns=drop_cols, errors='ignore')
    
    return X, y