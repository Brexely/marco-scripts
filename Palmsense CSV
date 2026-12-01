import pandas as pd
import re
import os
import numpy as np

file_path = r'C:\Users\Marco\Downloads\Carbon Paper blank 50 mVs co2 CV i.csv'

def extract_cv_data(file_path, target_v=0.0, tol=0.01):

    encoding = 'utf-16'
    try:
        with open(file_path, 'r', encoding='utf-16') as f:
            f.readline()
    except:
        encoding = 'cp1252'

    title_row_idx = None
    data_start_idx = None

    with open(file_path, 'r', encoding=encoding) as f:
        for i, line in enumerate(f):
            if "Carbon Paper" in line and title_row_idx is None:
                title_row_idx = i
            if "0.0" in line:
                data_start_idx = i
                break

    if title_row_idx is None or data_start_idx is None:
        return pd.DataFrame()

    titles_df = pd.read_csv(
        file_path,
        skiprows=title_row_idx,
        nrows=1,
        header=None,
        encoding=encoding,
        sep=None,
        engine='python'
    )

    headers = titles_df.iloc[0].tolist()

    df_data = pd.read_csv(
        file_path,
        skiprows=data_start_idx,
        header=None,
        encoding=encoding,
        sep=None,
        engine='python'
    )

    results = []

    for col_idx in range(0, len(headers) - 1, 2):

        experiment_name = str(headers[col_idx])

        if experiment_name == 'nan' or not experiment_name.strip() or experiment_name == 'V':
            continue

        scan_rate = re.search(r'(\d+)\s*mV/s', experiment_name, re.IGNORECASE)
        gas = re.search(r'(co2|n2)', experiment_name, re.IGNORECASE)
        scan_num = re.search(r'Scan\s*(\d+)', experiment_name, re.IGNORECASE)

        scan_val = scan_num.group(1) if scan_num else None

        # ONLY keep Scan 5
        if scan_val != "5":
            continue

        rate_val = scan_rate.group(1) if scan_rate else "Unknown"
        gas_val = gas.group(1).upper() if gas else "Unknown"

        # =========================
        # 🔥 FIX STARTS HERE
        # =========================

        V = pd.to_numeric(df_data.iloc[:, col_idx], errors='coerce')
        I = pd.to_numeric(df_data.iloc[:, col_idx + 1], errors='coerce')

        valid = ~(V.isna() | I.isna())
        V = V[valid]
        I = I[valid]

        mask = (V > target_v - tol) & (V < target_v + tol)

        V_sel = V[mask]
        I_sel = I[mask]

        if len(I_sel) < 2:
            continue

        # split into forward/backward sweep
        mid = len(I_sel) // 2

        i_fwd = np.mean(I_sel.iloc[:mid])
        i_bwd = np.mean(I_sel.iloc[mid:])

        results.append({
            "Experiment": experiment_name.strip(),
            "Gas": gas_val,
            "Scan Rate": rate_val,
            "Scan #": scan_val,
            "i_forward (uA)": i_fwd,
            "i_backward (uA)": i_bwd,
            "Δi (uA)": abs(i_fwd - i_bwd)
        })

    return pd.DataFrame(results)


# --- Execution ---
try:
    output = extract_cv_data(file_path)

    if not output.empty:
        print(f"Success! Found {len(output)} experiments.")
        print(output.to_string(index=False))

        save_path = os.path.join(os.getcwd(), "cv_extraction_results.csv")
        output.to_csv(save_path, index=False)

        print(f"\nSaved to: {save_path}")
    else:
        print("No valid data found.")

except Exception as e:
    print(f"An error occurred: {e}")