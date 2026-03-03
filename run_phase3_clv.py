"""
Phase 3: BG/NBD + Gamma-Gamma CLV Modeling
Standalone script — runs end-to-end without notebook state dependencies.
"""
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend — avoids display errors
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')

from lifetimes import BetaGeoFitter, GammaGammaFitter
from lifetimes.utils import summary_data_from_transaction_data

print("=" * 60)
print("PHASE 3: BG/NBD + Gamma-Gamma CLV Modeling")
print("=" * 60)

# ── Step 3.1: Load Data ───────────────────────────────────────
print("\n[1/9] Loading clean transactions...")
df = pd.read_csv('data/processed/clean_transactions.csv', parse_dates=['InvoiceDate'])
print(f"  Loaded {len(df):,} rows, {df['Customer ID'].nunique():,} customers")

# ── Step 3.2: Aggregate to order level ───────────────────────
print("\n[2/9] Aggregating to order level...")
df_orders = df.groupby(['Customer ID', 'Invoice']).agg(
    date=('InvoiceDate', 'first'),
    monetary_value=('Revenue', 'sum')
).reset_index()
print(f"  Aggregated to {len(df_orders):,} unique orders")

# ── Step 3.3: Create BG/NBD summary format ────────────────────
print("\n[3/9] Creating BG/NBD summary format (time unit: weeks)...")
summary = summary_data_from_transaction_data(
    df_orders,
    customer_id_col='Customer ID',
    datetime_col='date',
    monetary_value_col='monetary_value',
    observation_period_end=df_orders['date'].max(),
    freq='W'
)
print(f"  Summary shape: {summary.shape}")
print(f"  frequency stats: mean={summary['frequency'].mean():.2f}, max={summary['frequency'].max()}")
print(f"  T stats: mean={summary['T'].mean():.1f} weeks, max={summary['T'].max():.0f} weeks")

# ── Step 3.4: Fit BG/NBD Model ────────────────────────────────
print("\n[4/9] Fitting BG/NBD model (BetaGeoFitter)...")
bgf = BetaGeoFitter(penalizer_coef=0.001)
bgf.fit(
    summary['frequency'],
    summary['recency'],
    summary['T'],
    verbose=False
)
print("  BG/NBD Parameters:")
print(bgf.summary[['coef']].to_string())

# ── Step 3.5: Diagnostic plots ────────────────────────────────
print("\n[5/9] Saving diagnostic plots...")
from lifetimes.plotting import plot_frequency_recency_matrix, plot_probability_alive_matrix

# Plot 1: Frequency-Recency matrix (each plot on its own figure — lifetimes v0.11.3 doesn't support ax= param)
fig1 = plt.figure(figsize=(8, 6))
plot_frequency_recency_matrix(bgf)
plt.title('Expected Purchases (Next 90 Days)\nby Frequency & Recency')
plt.tight_layout()
plt.savefig('outputs/03_freq_recency_matrix.png', dpi=150, bbox_inches='tight')
plt.close(fig1)

# Plot 2: P(Alive) matrix
fig2 = plt.figure(figsize=(8, 6))
plot_probability_alive_matrix(bgf)
plt.title('P(Alive) by Frequency & Recency')
plt.tight_layout()
plt.savefig('outputs/03_bgnbd_diagnostics.png', dpi=150, bbox_inches='tight')
plt.close(fig2)

print("  Saved: outputs/03_freq_recency_matrix.png")
print("  Saved: outputs/03_bgnbd_diagnostics.png")


# ── Step 3.6: Predict P(alive) and 90-day purchases ──────────
print("\n[6/9] Computing P(alive) and 90-day purchase predictions...")
summary['p_alive'] = bgf.conditional_probability_alive(
    summary['frequency'], summary['recency'], summary['T']
)
summary['predicted_purchases_90d'] = bgf.conditional_expected_number_of_purchases_up_to_time(
    13, summary['frequency'], summary['recency'], summary['T']
)
print(f"  P(alive) — mean: {summary['p_alive'].mean():.3f}, "
      f"min: {summary['p_alive'].min():.3f}, max: {summary['p_alive'].max():.3f}")

# ── Step 3.7: Fit Gamma-Gamma Model ──────────────────────────
print("\n[7/9] Fitting Gamma-Gamma model (Monetary)...")
returning = summary[summary['frequency'] > 0].copy()
print(f"  Customers with repeat purchases (frequency > 0): {len(returning):,}")
print(f"  Customers excluded (one-time buyers, frequency = 0): {(summary['frequency']==0).sum():,}")

ggf = GammaGammaFitter(penalizer_coef=0.001)
ggf.fit(returning['frequency'], returning['monetary_value'])
print("  Gamma-Gamma Parameters:")
print(ggf.summary[['coef']].to_string())

summary.loc[returning.index, 'predicted_avg_order_value'] = ggf.conditional_expected_average_profit(
    returning['frequency'], returning['monetary_value']
)

# ── Step 3.8: Compute 12-month CLV ───────────────────────────
print("\n[8/9] Computing 12-month CLV (discount_rate=0.01/week)...")
clv_12m = ggf.customer_lifetime_value(
    bgf,
    returning['frequency'],
    returning['recency'],
    returning['T'],
    returning['monetary_value'],
    time=12,
    freq='W',
    discount_rate=0.01
)
summary['predicted_clv_12m'] = clv_12m
print(f"  CLV stats (returning customers):")
print(f"    mean: £{clv_12m.mean():,.2f}")
print(f"    median: £{clv_12m.median():,.2f}")
print(f"    max: £{clv_12m.max():,.2f}")

# ── Step 3.9: Merge with RFM, add tiers ──────────────────────
print("\n[9/9] Merging with RFM segments and computing CLV tiers...")
rfm = pd.read_csv('outputs/rfm_segments.csv')
rfm['Customer ID'] = rfm['Customer ID'].astype(str)
summary_out = summary.reset_index()
summary_out['Customer ID'] = summary_out['Customer ID'].astype(str)

rfm_clv = rfm.merge(
    summary_out[['Customer ID', 'p_alive', 'predicted_purchases_90d',
                 'predicted_clv_12m', 'predicted_avg_order_value']],
    on='Customer ID',
    how='left'
)

# CLV tiers (tertile based on returning customers only)
clv_vals = rfm_clv['predicted_clv_12m'].dropna()
p33 = clv_vals.quantile(0.33)
p67 = clv_vals.quantile(0.67)

def clv_tier(v):
    if pd.isna(v):      return 'Insufficient Data'
    elif v >= p67:      return 'High Value'
    elif v >= p33:      return 'Medium Value'
    else:               return 'Low Value'

rfm_clv['CLV_Tier'] = rfm_clv['predicted_clv_12m'].apply(clv_tier)
rfm_clv['LTV_CAC_Ratio'] = (rfm_clv['predicted_clv_12m'] / 15).round(2)

# Save outputs
rfm_clv.to_csv('outputs/clv_scores.csv', index=False)
rfm_clv.sort_values('predicted_clv_12m', ascending=False).head(10).to_csv(
    'outputs/top_10_customers.csv', index=False
)

print(f"  Saved: outputs/clv_scores.csv ({len(rfm_clv):,} customers)")
print(f"  Saved: outputs/top_10_customers.csv (top 10 by CLV)")

# ── Final summary ─────────────────────────────────────────────
print("\n" + "=" * 60)
print("=== SEGMENT CLV SUMMARY ===")
seg_clv = rfm_clv.groupby('Segment').agg(
    Customers=('Customer ID', 'count'),
    Avg_P_Alive=('p_alive', 'mean'),
    Avg_CLV_12m=('predicted_clv_12m', 'mean'),
    Total_CLV=('predicted_clv_12m', 'sum')
).round(2)
print(seg_clv.sort_values('Avg_CLV_12m', ascending=False).to_string())

print("\n=== CLV TIER DISTRIBUTION ===")
print(rfm_clv['CLV_Tier'].value_counts().to_string())

print("\n=== TOP 5 CUSTOMERS BY PREDICTED CLV ===")
top5 = rfm_clv.sort_values('predicted_clv_12m', ascending=False).head(5)
cols = ['Customer ID', 'Segment', 'p_alive', 'predicted_clv_12m', 'CLV_Tier', 'LTV_CAC_Ratio']
print(top5[cols].round(2).to_string(index=False))

print("\nPhase 3 complete. All outputs saved to outputs/")
