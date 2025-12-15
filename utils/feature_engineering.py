


# utils/feature_engineering.py ----------------------version 3 (Cleaned and Fixed)
import pandas as pd
import numpy as np 
from utils.logger import cprint

# ----------------------------------------
# 1. Feature Columns Used for the Model
# ----------------------------------------

feature_cols = [
    'Machine', 'DebugRVA', 'MajorImageVersion', 'MajorOSVersion',
    'ExportRVA', 'IatVRA', 'MajorLinkerVersion',
    'MinorLinkerVersion', 'NumberOfSections', 'SizeOfStackReserve',
    'DllCharacteristics', 'ResourceSize', 'BitcoinAddresses'
]




# ----------------------------------------
# 2. Load + Clean function (UPDATED FOR CLEAN OUTPUT)
# ----------------------------------------

def load_and_clean_data(path: str) -> pd.DataFrame:
    """
    Loads dataset, creates the multi-class target 'Family' using heuristics (hidden from output),
    and performs preprocessing compatible with stacking models.
    """

    cprint(f"[INFO] Loading dataset: {path}")
    df = pd.read_csv(path)
    
    # ---------------------
    # Drop Non-Feature/ID Columns
    # ---------------------
    
    ID_COLS = ['FileName', 'md5Hash'] 
    
    cols_to_drop = [c for c in ID_COLS if c in df.columns]
    df = df.drop(columns=cols_to_drop, errors='ignore')

    # ---------------------
    # Validate required columns
    # ---------------------
    
    missing_features = [c for c in feature_cols if c not in df.columns]
    if missing_features:
        raise ValueError(
            f"ERROR: Missing required feature columns: {missing_features}\n"
            f"Your CSV must include all features defined in feature_cols."
        )

    if 'Benign' not in df.columns:
        raise ValueError("ERROR: dataset must contain target column 'Benign'.")

    # -------------------------------------------------------------
    # MULTI-CLASS TARGET 
    # -------------------------------------------------------------
    
    # Assign default to 'Benign' 
    df['Family'] = np.where(df['Benign'] == 1, 'Benign', 'MALWARE')


    # Condition 1: WannaCry (Uses Debug Info)
    # NOTE: The definition of the target still relies on DebugSize, but the model DOES NOT use DebugSize as a feature.
    cond_wannacry = (df['Family'] == 'MALWARE') & (df['DebugSize'] > 0)
    df['Family'] = np.where(cond_wannacry, 'WannaCry', df['Family'])

    # Condition 2: Locky (Uses Export Info, No Debug Info)
    # NOTE: The definition of the target still relies on ExportSize, but the model DOES NOT use ExportSize as a feature.
    cond_locky = (df['Family'] == 'MALWARE') & (df['ExportSize'] > 0) & (df['DebugSize'] == 0)
    df['Family'] = np.where(cond_locky, 'Locky', df['Family'])

    # Condition 3: Petya (Stealthy/Small - Remaining MALWARE samples)
    df['Family'] = np.where(df['Family'] == 'MALWARE', 'Petya', df['Family'])
    

    # -------------------------------------------------------------
    # END OF MULTI-CLASS TARGET
    # -------------------------------------------------------------


    # ---------------------
    # Handle NaN values
    # ---------------------
    df = df.fillna(0)

    # ---------------------
    # Select final required features + both target columns
    # ---------------------
    keep_cols = feature_cols + ['Benign', 'Family']
    keep_cols = [c for c in keep_cols if c in df.columns] 
    df = df[keep_cols]


    # ---------------------
    # Optional: Remove duplicates
    # ---------------------
    before = len(df)
    df = df.drop_duplicates()
    after = len(df)

    if after != before:
        cprint(f"[INFO] Removed {before - after} duplicate rows.")

   
    cprint("[INFO] Dataset loaded, cleaned, and target variables prepared successfully.")
    return df





# ----------------------------------------
# 3. Get only feature names
# ----------------------------------------
def get_feature_names():
    return feature_cols