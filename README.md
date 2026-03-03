# E-Commerce Customer Lifetime Value & RFM Segmentation

**Dataset**: UCI Online Retail II | **Period**: Dec 2009 – Dec 2011 |
**Records**: 805,549 transactions | **Customers**: 5,878

A complete end-to-end customer analytics pipeline that segments customers by
behaviour (RFM), predicts their 12-month value using probabilistic modelling
(BG/NBD + Gamma-Gamma), and tracks loyalty over time through cohort retention
analysis — visualised in an interactive Power BI dashboard.

---

## Live Dashboard

![Power BI Dashboard](outputs/powerbi.png)

> **[View Interactive Dashboard →](https://app.powerbi.com/YOUR-LINK-HERE)**\
> _(Replace with your published Power BI Service link)_

---

## Key Results

| Metric                      | Value                      |
| --------------------------- | -------------------------- |
| Total Customers Analysed    | 5,878                      |
| Average Predicted CLV (12M) | £2,025                     |
| Average P(Alive)            | 91.9%                      |
| Average LTV:CAC Ratio       | 135×                       |
| Month 12 Cohort Retention   | 18.2%                      |
| Champions Revenue Share     | **47.1%** of total revenue |

---

## Output Charts

| Chart                                           | Description                                                                                |
| ----------------------------------------------- | ------------------------------------------------------------------------------------------ |
| ![EDA](outputs/01_eda_overview.png)             | Monthly revenue trend, seasonal peaks, revenue distribution, top countries                 |
| ![RFM](outputs/02_rfm_segments.png)             | Customer count per segment, revenue share (Champions = 47.1%), Recency vs Monetary scatter |
| ![BG/NBD](outputs/03_bgnbd_diagnostics.png)     | P(Alive) heatmap — BG/NBD model validation                                                 |
| ![Freq-Rec](outputs/03_freq_recency_matrix.png) | Expected purchases in 90 days by Frequency & Recency                                       |
| ![Cohort](outputs/04_cohort_heatmap.png)        | Cohort retention matrix — 26 cohorts, 12-month window                                      |
| ![CLV](outputs/clv_by_segment.png)              | Average predicted CLV by segment (Champions £3,600 vs Lost £270)                           |

---

## Tech Stack

| Tool                 | Purpose                                                                |
| -------------------- | ---------------------------------------------------------------------- |
| Python 3.11          | Core language                                                          |
| pandas               | Data cleaning, RFM scoring, cohort pivot                               |
| lifetimes            | BG/NBD (`BetaGeoFitter`) + Gamma-Gamma (`GammaGammaFitter`) CLV models |
| matplotlib / seaborn | All output visualisations                                              |
| Jupyter Notebook     | Analysis notebooks (Phases 1–4)                                        |
| Power BI Desktop     | Interactive 5-visual business dashboard with DAX measures              |

---

## Project Structure

```
customer-lifetime-value-retail/
├── notebooks/
│   ├── 01_data_cleaning.ipynb        # Phase 1: Data ingestion & cleaning
│   ├── 02_rfm_segmentation.ipynb     # Phase 2: RFM scoring & segmentation
│   ├── 03_clv_modeling.ipynb         # Phase 3: BG/NBD + Gamma-Gamma CLV
│   └── 04_cohort_analysis.ipynb      # Phase 4: Cohort retention analysis
├── data/
│   └── processed/                    # Cleaned CSVs (raw Excel excluded)
├── outputs/
│   ├── rfm_segments.csv              # RFM scores + segments (5,878 rows)
│   ├── clv_scores.csv                # CLV predictions + P(alive) per customer
│   ├── top_10_customers.csv          # Top 10 by predicted 12-month CLV
│   ├── cohort_retention.csv          # Retention matrix (26 cohorts)
│   └── *.png                         # All analysis charts
├── requirements.txt
└── README.md
```

---

## Setup & Run

```bash
# 1. Clone the repository
git clone https://github.com/YOUR-USERNAME/customer-lifetime-value-retail.git
cd customer-lifetime-value-retail

# 2. Create virtual environment
python -m venv venv
venv\Scripts\activate          # Windows
# source venv/bin/activate    # Mac/Linux

# 3. Install dependencies
pip install -r requirements.txt

# 4. Add the raw dataset
# Download 'Online Retail II.xlsx' from:
# https://archive.ics.uci.edu/dataset/502/online+retail+ii
# Place in: data/raw/

# 5. Run notebooks in order
jupyter notebook
# Open: 01 → 02 → 03 → 04
```

---

## Key Findings

- **Champions = 8% of customers, 47.1% of revenue** — extreme Pareto
  concentration
- **At Risk segment**: 20.1% revenue share with declining recency — highest
  churn risk by revenue volume
- **Month 1 retention**: Only 23% average — 77% of first-time buyers never
  return, making second-purchase conversion the highest-leverage CRM action
- **December cohort spike**: Customers acquired in Dec 2009 showed 50% retention
  at Month 11 — seasonal gift buyers return the following Christmas

---

## Data Source

[UCI Online Retail II Dataset](https://archive.ics.uci.edu/dataset/502/online+retail+ii)
— Chen, D., Sain, S., & Guo, K. (2012). _Data mining for the online retail
industry._ Journal of Database Marketing & Customer Strategy Management.
