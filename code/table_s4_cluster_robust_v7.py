"""Exploratory Table S4: OLS with participant-clustered CR1 uncertainty.

Run independently: python table_s4_cluster_robust_v7.py latency.csv output_folder
The full notebook calls run_table_s4_cluster(latency, OUTPUT_DIR) directly.
"""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from scipy.stats import t as student_t


def run_table_s4_cluster(latency_frame, output_dir):
    """Fit direction and switch models, using all available target changes.

    A->NA and switch 1 are the references. 95% CIs and two-sided p values use
    participant-clustered CR1 sandwich covariance with G-1 t degrees of freedom.
    Estimates are exploratory; no multiplicity correction is applied.
    """
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    needed = {'subject', 'sw', 'dir', 'delta'}
    if missing := needed.difference(latency_frame.columns):
        raise ValueError(f'Missing input columns: {sorted(missing)}')
    data = latency_frame.copy()
    data['dir'] = data['dir'].replace({'AI->NAI':'A->NA', 'NAI->AI':'NA->A'})
    data['delta'] = pd.to_numeric(data['delta'], errors='coerce')
    data['sw'] = pd.to_numeric(data['sw'], errors='coerce')
    data = data.replace([np.inf, -np.inf], np.nan).dropna(subset=['subject','dir','sw','delta']).copy()
    if data.empty or (data['sw'] % 1 != 0).any():
        raise ValueError('No valid input or non-integer switch identifiers.')
    data['sw'] = data['sw'].astype(int)
    if set(data['dir']) != {'A->NA', 'NA->A'} or set(data['sw']) != set(range(1, 8)):
        raise ValueError('Both directions and all seven switches must be present.')
    if data.duplicated(['subject','sw']).any():
        raise ValueError('Duplicate subject-switch rows are not allowed.')

    y = data['delta'].to_numpy(float)
    subject = data['subject'].to_numpy()
    groups = pd.unique(subject)
    n, g = len(data), len(groups)
    if g < 2:
        raise ValueError('At least two participant clusters are required.')
    specifications = {
        'direction': (np.column_stack([np.ones(n), (data['dir']=='NA->A').to_numpy(float)]),
                      ['Intercept (A->NA)', 'NA->A versus A->NA']),
        'switch': (np.column_stack([np.ones(n)] + [(data['sw']==s).to_numpy(float) for s in range(2,8)]),
                   ['Intercept (switch 1)'] + [f'Switch {s} versus switch 1' for s in range(2,8)]),
    }
    rows, diagnostics = [], []
    for name, (x, terms) in specifications.items():
        k = x.shape[1]
        if n <= k or np.linalg.matrix_rank(x) < k:
            raise ValueError(f'{name}: design matrix is rank deficient or sample is too small.')
        bread = np.linalg.inv(x.T @ x)
        beta = bread @ (x.T @ y)
        residual = y - x @ beta
        meat = np.zeros((k,k))
        for group in groups:
            selected = subject == group
            score = x[selected].T @ residual[selected]
            meat += np.outer(score, score)
        correction = (g / (g-1)) * ((n-1) / (n-k))
        covariance = correction * bread @ meat @ bread
        variances = np.diag(covariance)
        if np.any(variances <= 0) or not np.all(np.isfinite(variances)):
            raise ValueError(f'{name}: invalid clustered standard errors.')
        se = np.sqrt(variances)
        critical = student_t.ppf(.975, df=g-1)
        pvals = 2 * student_t.sf(np.abs(beta / se), df=g-1)
        for term, b, s, p in zip(terms, beta, se, pvals):
            rows.append({'model':name, 'term':term, 'estimate':b, 'clustered_se':s,
                         'ci_lower':b-critical*s, 'ci_upper':b+critical*s, 'p_value':p,
                         'n_boundaries':n, 'n_participants':g, 'df_t':g-1,
                         'inference':'CR1 participant-clustered OLS; exploratory; unadjusted'})
        diagnostics.append({'model':name, 'n_boundaries':n, 'n_participants':g,
                            'n_coefficients':k, 'design_rank':np.linalg.matrix_rank(x),
                            'cluster_df':g-1, 'cr1_correction':correction,
                            'residual_ss':float(residual @ residual)})
    table, diag = pd.DataFrame(rows), pd.DataFrame(diagnostics)
    data.to_csv(out/'Table_S4_model_input_cluster_OLS.csv', index=False)
    table.to_csv(out/'Table_S4_cluster_OLS_results.csv', index=False)
    diag.to_csv(out/'Table_S4_cluster_OLS_diagnostics.csv', index=False)
    return table, diag


if __name__ == '__main__':
    if len(sys.argv) != 3:
        raise SystemExit('Usage: python table_s4_cluster_robust_v7.py latency.csv output_folder')
    results, diagnostics = run_table_s4_cluster(pd.read_csv(sys.argv[1]), sys.argv[2])
    print(results.to_string(index=False))
    print(diagnostics.to_string(index=False))
