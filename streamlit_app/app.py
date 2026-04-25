"""CLTV Intelligence Platform — BG/NBD + Gamma-Gamma Models"""
import warnings; warnings.filterwarnings('ignore')
import re, hashlib
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from lifetimes import BetaGeoFitter, GammaGammaFitter
from lifetimes.utils import summary_data_from_transaction_data

# ── PAGE CONFIG ───────────────────────────────────────────────────────────────
st.set_page_config(page_title="CLTV Intelligence", page_icon="💎",
                   layout="wide", initial_sidebar_state="expanded")

# ── CSS ───────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
[data-testid="metric-container"] {
    background:#1a1d2e; border:1px solid #252840;
    border-radius:12px; padding:16px 20px 12px;
}
[data-testid="metric-container"] label {
    color:#6b7280!important; font-size:0.72rem!important;
    font-weight:600!important; text-transform:uppercase; letter-spacing:.07em;
}
[data-testid="stMetricValue"] {
    color:#f1f5f9!important; font-size:1.5rem!important; font-weight:700!important;
}
/* gap between metric columns */
[data-testid="column"] { padding:0 6px!important; }
[data-testid="stSidebar"] { background:#0e1017!important; border-right:1px solid #1e2130; }
[data-testid="stSidebar"] .block-container { padding:1.5rem 1rem; }
/* nav radio spacing */
[data-testid="stSidebar"] [role="radiogroup"] label { padding:6px 8px; border-radius:6px; }
.stTabs [data-baseweb="tab-list"] { background:#1a1d2e; border-radius:8px; padding:4px; gap:3px; }
.stTabs [data-baseweb="tab"] { border-radius:6px; color:#8b92a5; font-size:.85rem; font-weight:500; }
.stTabs [aria-selected="true"] { background:#7c83fd!important; color:white!important; }
h1.grad {
    background:linear-gradient(120deg,#7c83fd 0%,#c084fc 100%);
    -webkit-background-clip:text; -webkit-text-fill-color:transparent;
    background-clip:text; font-size:1.85rem; font-weight:800; margin:0 0 1.2rem;
}
.insight {
    background:#1a1d2e; border-left:4px solid #7c83fd;
    border-radius:0 8px 8px 0; padding:10px 16px; margin:8px 0 12px;
    font-size:.87rem; color:#cbd5e1; line-height:1.6;
}
.seg-card {
    background:#1a1d2e; border:1px solid #252840;
    border-radius:10px; padding:14px 16px; margin:6px 0;
}
.stDownloadButton>button {
    background:#7c83fd!important; color:white!important;
    border:none!important; border-radius:8px!important;
    padding:8px 18px!important; font-weight:600!important;
}
hr { border-color:#1e2130; margin:1rem 0; }
#MainMenu,footer,header { visibility:hidden; }
.block-container { padding:2rem 2.5rem 2rem; }
</style>
""", unsafe_allow_html=True)

# ── CONSTANTS ─────────────────────────────────────────────────────────────────
SEG_COLORS = {
    'champions':'#7c83fd', 'loyal_customers':'#4ade80',
    'potential_loyalists':'#60a5fa', 'new_customers':'#34d399',
    'promising':'#a3e635', 'need_attention':'#fbbf24',
    'about_to_sleep':'#f97316', 'at_Risk':'#ef4444',
    'cant_loose':'#dc2626', 'hibernating':'#6b7280', 'other':'#9ca3af',
}
SEG_META = {
    'champions':           ('💎','Recent, frequent, highest spenders.',
                            'Reward — VIP perks, early access, referral programs.'),
    'loyal_customers':     ('⭐','Consistent buyers, good spend, promo-responsive.',
                            'Upsell — premium tiers, bundles, loyalty upgrades.'),
    'potential_loyalists': ('🚀','Recent, average frequency, high conversion potential.',
                            'Nurture — personalised recs, loyalty onboarding.'),
    'new_customers':       ('👋','Bought recently but only once or twice.',
                            'Welcome — onboarding series, full product range intro.'),
    'promising':           ('🌱',"Recent but haven't spent much yet.",
                            'Convert — trial discounts, relationship building.'),
    'need_attention':      ('⚠️','Above-average RFM but starting to slip.',
                            'Re-engage — limited-time offers, personalised emails.'),
    'about_to_sleep':      ('😴','Below-average recency, frequency, and spend.',
                            "Wake up — 'We miss you' + 15% discount."),
    'at_Risk':             ('🔴','Once big spenders — long since last purchase.',
                            'Win back — reactivation campaign, free shipping.'),
    'cant_loose':          ('🆘','Highest-value customers who have gone dark.',
                            'Emergency — all channels, max discount, personal outreach.'),
    'hibernating':         ('❄️','Long inactive, low value. Likely churned.',
                            'Sunset or aggressive win-back — assess ROI carefully.'),
    'other':               ('❓','Uncategorised.','Investigate manually.'),
}
SEG_MAP = {
    r'[1-2][1-2]':'hibernating', r'[1-2][3-4]':'at_Risk',
    r'[1-2]5':'cant_loose',      r'3[1-2]':'about_to_sleep',
    r'33':'need_attention',      r'[3-4][4-5]':'loyal_customers',
    r'41':'promising',           r'51':'new_customers',
    r'[4-5][2-3]':'potential_loyalists', r'5[4-5]':'champions',
}
TIER_COLORS = {
    'Bronze':'#92400e','Silver':'#94a3b8','Gold':'#d97706',
    'Platinum':'#60a5fa','Diamond':'#7c83fd',
}
_PL = dict(
    template='plotly_dark', paper_bgcolor='rgba(0,0,0,0)',
    plot_bgcolor='rgba(26,29,46,0.8)',
    font=dict(color='#e2e8f0', family='Inter,system-ui,sans-serif', size=12),
    xaxis=dict(gridcolor='#252840', linecolor='#252840', zeroline=False),
    yaxis=dict(gridcolor='#252840', linecolor='#252840', zeroline=False),
    legend=dict(bgcolor='rgba(26,29,46,.95)', bordercolor='#252840', borderwidth=1),
    hoverlabel=dict(bgcolor='#1e2130', bordercolor='#2d3147', font_color='#e2e8f0'),
    margin=dict(l=20,r=20,t=50,b=20),
)

# ── HELPERS ───────────────────────────────────────────────────────────────────
def pl(**kw): return {**_PL, **kw}

def fmt(v):
    if pd.isna(v): return "—"
    if v >= 1e6:   return f"£{v/1e6:.2f}M"
    if v >= 1e3:   return f"£{v/1e3:.1f}K"
    return f"£{v:,.0f}"

def grad(text): st.markdown(f'<h1 class="grad">{text}</h1>', unsafe_allow_html=True)
def callout(text): st.markdown(f'<div class="insight">{text}</div>', unsafe_allow_html=True)

def safe_qcut(s, q, labels):
    try:
        return pd.qcut(s, q, labels=labels, duplicates='drop')
    except Exception:
        return pd.Series([labels[len(labels)//2]]*len(s), index=s.index, dtype='object')

def dkey(df):
    return hashlib.md5(pd.util.hash_pandas_object(df, index=True).values.tobytes()).hexdigest()

def seg_of(row):
    for pat, seg in SEG_MAP.items():
        if re.match(pat, str(row['RF_Score'])): return seg
    return 'other'

# ── DATA LOADING ──────────────────────────────────────────────────────────────
def _clean(raw: pd.DataFrame) -> pd.DataFrame:
    df = raw.copy()
    df.columns = df.columns.str.strip()
    df = df[df['Customer ID'].notna()]
    df['Customer ID'] = df['Customer ID'].astype(int)
    df = df[(df['Quantity'] > 0) & (df['Price'] > 0)]
    df['InvoiceDate'] = pd.to_datetime(df['InvoiceDate'])
    df['Total'] = df['Quantity'] * df['Price']
    df['YearMonth'] = df['InvoiceDate'].dt.to_period('M').astype(str)
    return df.reset_index(drop=True)

@st.cache_data(show_spinner=False)
def load_path(p: str) -> pd.DataFrame:
    return _clean(pd.read_csv(p))

# ── ANALYTICS ─────────────────────────────────────────────────────────────────
@st.cache_data(show_spinner=False)
def get_rfm(_key: str, df: pd.DataFrame) -> pd.DataFrame:
    latest = df['InvoiceDate'].max()
    rfm = df.groupby('Customer ID').agg(
        Recency=('InvoiceDate', lambda x: (latest - x.max()).days),
        Frequency=('Invoice','nunique'),
        Monetary=('Total','sum'),
    ).reset_index()
    rfm = rfm[(rfm['Monetary'] > 0) & (rfm['Frequency'] > 0)]
    rfm['R'] = safe_qcut(rfm['Recency'], 5, [5,4,3,2,1])
    rfm['F'] = safe_qcut(rfm['Frequency'].rank(method='first'), 5, [1,2,3,4,5])
    rfm['M'] = safe_qcut(rfm['Monetary'], 5, [1,2,3,4,5])
    rfm['RF_Score'] = rfm['R'].astype(str) + rfm['F'].astype(str)
    rfm['RFM_Score'] = rfm['R'].astype(int) + rfm['F'].astype(int) + rfm['M'].astype(int)
    rfm['Segment'] = rfm.apply(seg_of, axis=1)
    return rfm

@st.cache_resource(show_spinner=False)
def get_cltv(key: str, _df: pd.DataFrame, weeks: int) -> tuple:
    obs_end = _df['InvoiceDate'].max()
    bgf_s = summary_data_from_transaction_data(
        _df, 'Customer ID', 'InvoiceDate',
        observation_period_end=obs_end, freq='W',
    )
    mean_val = _df.groupby('Customer ID')['Total'].mean()
    bgf_s['monetary_value'] = mean_val
    bgf_s = bgf_s[bgf_s['monetary_value'] > 0].copy()

    bgf = BetaGeoFitter(penalizer_coef=0.001)
    bgf.fit(bgf_s['frequency'], bgf_s['recency'], bgf_s['T'])

    repeat = bgf_s[bgf_s['frequency'] > 0].copy()
    ggf = GammaGammaFitter(penalizer_coef=0.001)
    ggf.fit(repeat['frequency'], repeat['monetary_value'])

    bgf_s['pred_purchases'] = bgf.conditional_expected_number_of_purchases_up_to_time(
        weeks, bgf_s['frequency'], bgf_s['recency'], bgf_s['T'])

    pop_mean = float(repeat['monetary_value'].mean())
    pred_mon = np.full(len(bgf_s), pop_mean, dtype=float)
    rmask = bgf_s['frequency'].values > 0
    if rmask.any():
        pred_mon[rmask] = ggf.conditional_expected_average_profit(
            bgf_s['frequency'].values[rmask], bgf_s['monetary_value'].values[rmask])
    bgf_s['pred_monetary'] = pred_mon
    bgf_s['CLTV'] = bgf_s['pred_purchases'] * bgf_s['pred_monetary']
    bgf_s['p_alive'] = bgf.conditional_probability_alive(
        bgf_s['frequency'], bgf_s['recency'], bgf_s['T'])
    bgf_s['CLTV_Tier'] = safe_qcut(bgf_s['CLTV'], 5,
                                    ['Bronze','Silver','Gold','Platinum','Diamond'])
    return bgf_s.reset_index(), bgf, ggf

@st.cache_data(show_spinner=False)
def get_cohorts(_key: str, df: pd.DataFrame) -> pd.DataFrame:
    d = df[['Customer ID','InvoiceDate']].copy()
    d['CohortMonth'] = d.groupby('Customer ID')['InvoiceDate']\
                        .transform('min').dt.to_period('M')
    d['OrderMonth']  = d['InvoiceDate'].dt.to_period('M')
    d['Idx'] = (d['OrderMonth'] - d['CohortMonth']).apply(lambda x: x.n)
    counts = d.groupby(['CohortMonth','Idx'])['Customer ID'].nunique().unstack(fill_value=0)
    counts = counts.iloc[:, :13]
    sizes  = counts.iloc[:, 0]
    return (counts.divide(sizes, axis=0) * 100).round(1)

# ── SIDEBAR ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 💎 CLTV Intelligence")
    st.markdown("*BG/NBD · Gamma-Gamma · RFM*")
    st.markdown("---")
    PAGES = ["🏠 Overview","🔍 Data Explorer","🧮 RFM Segmentation",
             "📈 CLTV Prediction","🔎 Customer Lookup","💼 Business Insights"]
    page = st.radio("Navigation", PAGES, label_visibility="collapsed")
    st.markdown("---")

# ── LOAD DATA ─────────────────────────────────────────────────────────────────
with st.spinner("Loading dataset…"):
    df_raw = load_path("online_retail_II.csv")

# ── SIDEBAR FILTERS ───────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("**Filters**")
    if 'Country' in df_raw.columns:
        countries = ["All"] + sorted(df_raw['Country'].dropna().unique().tolist())
        country = st.selectbox("Country", countries)
    else:
        country = "All"
    dmin = df_raw['InvoiceDate'].min().date()
    dmax = df_raw['InvoiceDate'].max().date()
    date_range = st.date_input("Date range", value=[dmin, dmax],
                                min_value=dmin, max_value=dmax)

df = df_raw.copy()
if country != "All":
    df = df[df['Country'] == country]
if len(date_range) == 2:
    df = df[(df['InvoiceDate'].dt.date >= date_range[0]) &
            (df['InvoiceDate'].dt.date <= date_range[1])]

if len(df) < 50:
    st.warning("Too few rows after filtering — adjust filters.")
    st.stop()

KEY = dkey(df)

# ══════════════════════════════════════════════════════════════════════════════
# PAGE: OVERVIEW
# ══════════════════════════════════════════════════════════════════════════════
if page == "🏠 Overview":
    grad("Business Overview")

    rev    = df['Total'].sum()
    custs  = df['Customer ID'].nunique()
    orders = df['Invoice'].nunique()
    aov    = rev / orders

    c1,c2,c3,c4 = st.columns(4)
    c1.metric("Total Revenue",    fmt(rev))
    c2.metric("Unique Customers", f"{custs:,}")
    c3.metric("Transactions",     f"{orders:,}")
    c4.metric("Avg Order Value",  fmt(aov))

    st.markdown("<br>", unsafe_allow_html=True)

    monthly = df.groupby('YearMonth').agg(
        Revenue=('Total','sum'),
        Customers=('Customer ID','nunique')
    ).reset_index().sort_values('YearMonth')

    fig = make_subplots(specs=[[{"secondary_y":True}]])
    fig.add_trace(go.Bar(x=monthly['YearMonth'], y=monthly['Revenue'],
        name='Revenue', marker_color='#7c83fd', opacity=.85), secondary_y=False)
    fig.add_trace(go.Scatter(x=monthly['YearMonth'], y=monthly['Customers'],
        name='Active Customers', line=dict(color='#4ade80',width=2),
        mode='lines+markers'), secondary_y=True)
    fig.update_layout(**pl(title='Monthly Revenue & Active Customers', hovermode='x unified'))
    fig.update_yaxes(title_text="Revenue (£)", secondary_y=False, gridcolor='#252840')
    fig.update_yaxes(title_text="Customers", secondary_y=True, showgrid=False)
    st.plotly_chart(fig, use_container_width=True)

    left, right = st.columns([3,2])
    with left:
        first_p = df.groupby('Customer ID')['InvoiceDate'].min()\
                    .dt.to_period('M').astype(str).rename('FirstMonth')
        dm = df.merge(first_p, on='Customer ID')
        dm['Type'] = np.where(dm['YearMonth'] == dm['FirstMonth'], 'New', 'Returning')
        ct = dm.groupby(['YearMonth','Type'])['Customer ID'].nunique().reset_index()
        ct.columns = ['YearMonth','Type','Count']
        ct = ct.sort_values('YearMonth')
        fig2 = px.area(ct, x='YearMonth', y='Count', color='Type',
                       title='New vs Returning Customers',
                       color_discrete_map={'New':'#4ade80','Returning':'#7c83fd'})
        fig2.update_layout(**pl())
        st.plotly_chart(fig2, use_container_width=True)

    with right:
        cr = df.groupby('Customer ID')['Total'].sum().sort_values(ascending=False).reset_index()
        cr['CumPct']  = cr['Total'].cumsum() / cr['Total'].sum() * 100
        cr['CustPct'] = np.arange(1, len(cr)+1) / len(cr) * 100
        idx80 = (cr['CumPct'] - 80).abs().idxmin()
        p80   = cr.loc[idx80, 'CustPct']
        fig3 = go.Figure()
        fig3.add_trace(go.Scatter(x=cr['CustPct'], y=cr['CumPct'],
            mode='lines', line=dict(color='#7c83fd',width=2),
            fill='tozeroy', fillcolor='rgba(124,131,253,.15)'))
        fig3.add_hline(y=80, line_dash='dash', line_color='#4ade80',
                       annotation_text=f"80% revenue ← top {p80:.1f}% customers",
                       annotation_font_color='#4ade80')
        fig3.update_layout(**pl(title='Revenue Concentration (Pareto)',
                                xaxis_title='% of Customers',
                                yaxis_title='% of Revenue'))
        st.plotly_chart(fig3, use_container_width=True)

    if 'Country' in df.columns:
        cr2 = df.groupby('Country')['Total'].sum().nlargest(10).reset_index()
        fig4 = px.bar(cr2, x='Total', y='Country', orientation='h',
                      title='Top 10 Countries by Revenue',
                      color='Total', color_continuous_scale='Purp',
                      text=[fmt(v) for v in cr2['Total']])
        fig4.update_traces(textposition='outside')
        fig4.update_layout(**pl(coloraxis_showscale=False,
                                yaxis=dict(autorange='reversed',gridcolor='#252840')))
        st.plotly_chart(fig4, use_container_width=True)

# ══════════════════════════════════════════════════════════════════════════════
# PAGE: DATA EXPLORER
# ══════════════════════════════════════════════════════════════════════════════
elif page == "🔍 Data Explorer":
    grad("Data Explorer")
    t1,t2,t3 = st.tabs(["📋 Raw Data","📊 Distributions","🗓️ Time Patterns"])

    with t1:
        c1,c2,c3 = st.columns(3)
        c1.metric("Rows", f"{len(df):,}")
        c2.metric("Columns", len(df.columns))
        c3.metric("Date Span", f"{df['InvoiceDate'].min().strftime('%b %Y')} – "
                               f"{df['InvoiceDate'].max().strftime('%b %Y')}")
        st.dataframe(df.head(300), use_container_width=True, height=380)
        missing = df.isnull().sum()
        missing = missing[missing > 0]
        if len(missing):
            st.markdown("**Missing values after cleaning:**")
            st.dataframe(missing.rename("Missing Count").reset_index(), use_container_width=True)
        else:
            st.success("No missing values after cleaning.")

    with t2:
        c1,c2 = st.columns(2)
        with c1:
            cap = df['Total'].quantile(.99)
            fig = px.histogram(df[df['Total']<cap], x='Total', nbins=80,
                               title='Transaction Value Distribution',
                               color_discrete_sequence=['#7c83fd'])
            fig.update_layout(**pl())
            st.plotly_chart(fig, use_container_width=True)
        with c2:
            cap2 = df['Quantity'].quantile(.99)
            fig = px.histogram(df[df['Quantity']<cap2], x='Quantity', nbins=60,
                               title='Quantity per Line Item',
                               color_discrete_sequence=['#4ade80'])
            fig.update_layout(**pl())
            st.plotly_chart(fig, use_container_width=True)

        cspend = df.groupby('Customer ID')['Total'].sum()
        cap3   = cspend.quantile(.95)
        fig = px.histogram(cspend[cspend<cap3], nbins=80,
                           title='Customer Total Spend Distribution (95th pct cap)',
                           color_discrete_sequence=['#c084fc'])
        fig.update_layout(**pl())
        st.plotly_chart(fig, use_container_width=True)

    with t3:
        daily = df.groupby(df['InvoiceDate'].dt.date)['Total'].sum().reset_index()
        daily.columns = ['Date','Revenue']
        fig = px.line(daily, x='Date', y='Revenue', title='Daily Revenue Trend')
        fig.update_traces(line_color='#7c83fd', line_width=1.5)
        fig.update_layout(**pl())
        st.plotly_chart(fig, use_container_width=True)

        c1,c2 = st.columns(2)
        with c1:
            order = ['Monday','Tuesday','Wednesday','Thursday','Friday','Saturday','Sunday']
            da = df.copy()
            da['DayOfWeek'] = df['InvoiceDate'].dt.day_name()
            da = da.groupby('DayOfWeek')['Total'].sum().reindex(order).reset_index()
            fig2 = px.bar(da, x='DayOfWeek', y='Total', title='Revenue by Day of Week',
                          color='Total', color_continuous_scale='Purp',
                          text=[fmt(v) for v in da['Total']])
            fig2.update_traces(textposition='outside')
            fig2.update_layout(**pl(coloraxis_showscale=False))
            st.plotly_chart(fig2, use_container_width=True)
        with c2:
            ha = df.copy()
            ha['Hour'] = df['InvoiceDate'].dt.hour
            ha = ha.groupby('Hour')['Total'].sum().reset_index()
            fig3 = px.bar(ha, x='Hour', y='Total', title='Revenue by Hour of Day',
                          color='Total', color_continuous_scale='Blues')
            fig3.update_layout(**pl(coloraxis_showscale=False))
            st.plotly_chart(fig3, use_container_width=True)

# ══════════════════════════════════════════════════════════════════════════════
# PAGE: RFM SEGMENTATION
# ══════════════════════════════════════════════════════════════════════════════
elif page == "🧮 RFM Segmentation":
    grad("RFM Segmentation")
    with st.spinner("Computing RFM scores…"):
        rfm = get_rfm(KEY, df)

    c1,c2,c3,c4 = st.columns(4)
    c1.metric("Customers Analysed", f"{len(rfm):,}")
    c2.metric("Avg Recency",        f"{rfm['Recency'].mean():.0f} days")
    c3.metric("Avg Frequency",      f"{rfm['Frequency'].mean():.1f} orders")
    c4.metric("Avg Spend",          fmt(rfm['Monetary'].mean()))

    t1,t2,t3,t4 = st.tabs(["📊 Segments","🌐 Visual","🔥 Heatmaps","📋 Table"])

    with t1:
        seg_sum = rfm.groupby('Segment').agg(
            Customers=('Customer ID','count'),
            Avg_Recency=('Recency','mean'),
            Avg_Frequency=('Frequency','mean'),
            Avg_Spend=('Monetary','mean'),
            Total_Revenue=('Monetary','sum'),
        ).reset_index().sort_values('Customers', ascending=False)

        c1,c2 = st.columns([3,2])
        with c1:
            fig = go.Figure(go.Bar(
                x=seg_sum['Customers'], y=seg_sum['Segment'], orientation='h',
                marker=dict(color=[SEG_COLORS.get(s,'#9ca3af') for s in seg_sum['Segment']]),
                text=seg_sum['Customers'], textposition='outside'))
            fig.update_layout(**pl(title='Customer Count by Segment',
                                   yaxis=dict(autorange='reversed',gridcolor='#252840'),
                                   height=420))
            st.plotly_chart(fig, use_container_width=True)
        with c2:
            fig2 = px.pie(seg_sum, values='Total_Revenue', names='Segment',
                          title='Revenue Share by Segment', hole=.5,
                          color='Segment', color_discrete_map=SEG_COLORS)
            fig2.update_layout(**pl())
            st.plotly_chart(fig2, use_container_width=True)

        st.markdown("**Segment Playbook**")
        cols = st.columns(2)
        for i,(seg,(icon,desc,action)) in enumerate(SEG_META.items()):
            color = SEG_COLORS.get(seg,'#9ca3af')
            n = int(seg_sum.loc[seg_sum['Segment']==seg,'Customers'].sum()) if seg in seg_sum['Segment'].values else 0
            with cols[i%2]:
                st.markdown(f"""
                <div class='seg-card'>
                  <div style='display:flex;align-items:center;gap:8px;margin-bottom:6px'>
                    <span style='font-size:1.3rem'>{icon}</span>
                    <span style='font-weight:700;color:{color}'>{seg.replace('_',' ').title()}</span>
                    <span style='color:#6b7280;font-size:.75rem;margin-left:4px'>({n:,} customers)</span>
                  </div>
                  <div style='color:#94a3b8;font-size:.82rem;margin-bottom:4px'>{desc}</div>
                  <div style='color:#a5b4fc;font-size:.8rem;font-weight:500'>▶ {action}</div>
                </div>""", unsafe_allow_html=True)

    with t2:
        fig = px.treemap(rfm, path=['Segment'], values='Monetary',
                         color='Segment', color_discrete_map=SEG_COLORS,
                         title='Revenue Treemap by Segment')
        fig.update_layout(**pl(margin=dict(t=50,l=5,r=5,b=5)))
        st.plotly_chart(fig, use_container_width=True)

        samp = rfm.sample(min(3000,len(rfm)), random_state=42)
        fig2 = px.scatter_3d(samp, x='Recency', y='Frequency', z='Monetary',
                             color='Segment', color_discrete_map=SEG_COLORS, opacity=.65,
                             title='3D RFM Distribution',
                             labels={'Recency':'Recency (days)','Monetary':'Spend (£)'})
        fig2.update_layout(**pl(scene=dict(
            xaxis=dict(backgroundcolor='#1a1d2e',gridcolor='#2d3147'),
            yaxis=dict(backgroundcolor='#1a1d2e',gridcolor='#2d3147'),
            zaxis=dict(backgroundcolor='#1a1d2e',gridcolor='#2d3147'))))
        st.plotly_chart(fig2, use_container_width=True)

        rfm_num = rfm.assign(R=rfm['R'].astype(int), F=rfm['F'].astype(int), M=rfm['M'].astype(int))
        profile = rfm_num.groupby('Segment').agg(R=('R','mean'),F=('F','mean'),M=('M','mean')).reset_index()
        sel = st.multiselect("Select segments for radar comparison",
                             profile['Segment'].tolist(),
                             default=['champions','loyal_customers','at_Risk','hibernating'])
        fig3 = go.Figure()
        for _,row in profile[profile['Segment'].isin(sel)].iterrows():
            fig3.add_trace(go.Scatterpolar(
                r=[float(row['R']),float(row['F']),float(row['M'])],
                theta=['Recency','Frequency','Monetary'],
                fill='toself', name=row['Segment'],
                line_color=SEG_COLORS.get(row['Segment'],'#9ca3af'), opacity=.75))
        fig3.update_layout(**pl(
            polar=dict(radialaxis=dict(visible=True,range=[0,5],gridcolor='#2d3147'),
                       angularaxis=dict(gridcolor='#2d3147'),bgcolor='#1a1d2e'),
            title='RFM Radar: Segment Profiles'))
        st.plotly_chart(fig3, use_container_width=True)

    with t3:
        c1,c2 = st.columns(2)
        with c1:
            hm = pd.crosstab(rfm['R'], rfm['F'])
            fig = px.imshow(hm, text_auto=True, aspect='auto',
                            title='Customer Count — R×F Heatmap',
                            labels=dict(x='Frequency Score →',y='← Recency Score'),
                            color_continuous_scale='Purp')
            fig.update_layout(**pl())
            st.plotly_chart(fig, use_container_width=True)
        with c2:
            hm2 = rfm.pivot_table('Monetary','R','F',aggfunc='mean')
            fig2 = px.imshow(hm2, text_auto='.0f', aspect='auto',
                             title='Avg Spend (£) — R×F Heatmap',
                             labels=dict(x='Frequency Score →',y='← Recency Score'),
                             color_continuous_scale='Greens')
            fig2.update_layout(**pl())
            st.plotly_chart(fig2, use_container_width=True)

    with t4:
        seg_f = st.multiselect("Filter segments", sorted(rfm['Segment'].unique()),
                               default=sorted(rfm['Segment'].unique()))
        show = rfm[rfm['Segment'].isin(seg_f)].sort_values('Monetary', ascending=False)
        st.dataframe(show.reset_index(drop=True), use_container_width=True, height=420)
        st.download_button("⬇ Download RFM Table",
                           show.to_csv(index=False).encode(),
                           "rfm_segments.csv","text/csv")

# ══════════════════════════════════════════════════════════════════════════════
# PAGE: CLTV PREDICTION
# ══════════════════════════════════════════════════════════════════════════════
elif page == "📈 CLTV Prediction":
    grad("CLTV Prediction  ·  BG/NBD + Gamma-Gamma")

    with st.sidebar:
        st.markdown("**Model Settings**")
        weeks = st.slider("Prediction horizon (weeks)", 4, 104, 24)

    callout("<b>BG/NBD</b> — estimates number of future transactions per customer based on historical purchase patterns. "
            "<b>Gamma-Gamma</b> — estimates expected transaction value conditional on being active. "
            "CLTV = predicted purchases × predicted order value.")

    with st.spinner("Fitting probabilistic models…"):
        try:
            summ, bgf, ggf = get_cltv(KEY + str(weeks), df, weeks)
            st.session_state['bgf']        = bgf
            st.session_state['ggf']        = ggf
            st.session_state['summ']       = summ
            st.session_state['cltv_weeks'] = weeks
        except Exception as e:
            st.error(f"Model fitting failed: {e}"); st.stop()

    c1,c2,c3,c4 = st.columns(4)
    c1.metric("Customers Modelled",        f"{len(summ):,}")
    c2.metric(f"Total CLTV ({weeks}w)",    fmt(summ['CLTV'].sum()))
    c3.metric("Median CLTV",               fmt(summ['CLTV'].median()))
    c4.metric("Top-10% threshold",         fmt(summ['CLTV'].quantile(.9)))

    t1,t2,t3,t4 = st.tabs(["🏆 Rankings","📊 Distributions","🔬 Model Diagnostics","📋 Full Table"])

    with t1:
        c1,c2 = st.columns(2)
        with c1:
            topn = st.slider("Top N", 10, 50, 20, key='topn')
            top  = summ.nlargest(topn,'CLTV').reset_index(drop=True)
            fig  = go.Figure(go.Bar(
                x=top['CLTV'], y=top['Customer ID'].astype(str), orientation='h',
                marker=dict(color=top['CLTV'], colorscale='Purp', line=dict(width=0)),
                text=[fmt(v) for v in top['CLTV']], textposition='outside'))
            fig.update_layout(**pl(title=f'Top {topn} Customers by Predicted CLTV',
                                   yaxis=dict(autorange='reversed',gridcolor='#252840'),
                                   height=max(380,topn*22)))
            st.plotly_chart(fig, use_container_width=True)
        with c2:
            actual = df.groupby('Customer ID')['Total'].sum().reset_index()
            actual.columns = ['Customer ID','ActualSpend']
            sc = summ.merge(actual, on='Customer ID')
            fig2 = px.scatter(sc.sample(min(3000,len(sc)),random_state=42),
                              x='ActualSpend', y='CLTV', color='CLTV_Tier',
                              color_discrete_map=TIER_COLORS, opacity=.65,
                              title='Predicted CLTV vs Historical Spend',
                              labels={'ActualSpend':'Historical Spend (£)',
                                      'CLTV':f'Predicted CLTV {weeks}w (£)'})
            fig2.update_layout(**pl())
            st.plotly_chart(fig2, use_container_width=True)

        tier_alive = summ.groupby('CLTV_Tier')['p_alive'].mean().reset_index()
        tier_alive['CLTV_Tier'] = pd.Categorical(tier_alive['CLTV_Tier'],
                                   categories=['Bronze','Silver','Gold','Platinum','Diamond'])
        tier_alive = tier_alive.sort_values('CLTV_Tier')
        fig3 = px.bar(tier_alive, x='CLTV_Tier', y='p_alive',
                      title='Average P(Alive) by CLTV Tier',
                      color='CLTV_Tier', color_discrete_map=TIER_COLORS,
                      text=[f"{v:.1%}" for v in tier_alive['p_alive']])
        fig3.update_traces(textposition='outside')
        fig3.update_layout(**pl(showlegend=False,
                                yaxis=dict(range=[0,1.12],gridcolor='#252840')))
        st.plotly_chart(fig3, use_container_width=True)

    with t2:
        c1,c2 = st.columns(2)
        with c1:
            cap = summ['CLTV'].quantile(.99)
            fig = px.histogram(summ[summ['CLTV']<cap], x='CLTV', nbins=80,
                               title='CLTV Distribution (99th pct cap)',
                               color_discrete_sequence=['#7c83fd'])
            fig.update_layout(**pl())
            st.plotly_chart(fig, use_container_width=True)
        with c2:
            tc = summ['CLTV_Tier'].value_counts().reset_index()
            tc.columns = ['Tier','Count']
            fig2 = px.pie(tc, values='Count', names='Tier', hole=.5,
                          title='Customers by CLTV Tier',
                          color='Tier', color_discrete_map=TIER_COLORS)
            fig2.update_layout(**pl())
            st.plotly_chart(fig2, use_container_width=True)

        fig3 = px.scatter(summ.sample(min(3000,len(summ)),random_state=42),
                          x='frequency', y='pred_purchases', color='CLTV',
                          color_continuous_scale='Purp', opacity=.6,
                          title='Historical Frequency vs Predicted Purchases',
                          labels={'frequency':'Historical Repeat Purchases',
                                  'pred_purchases':f'Predicted Purchases ({weeks}w)'})
        fig3.update_layout(**pl())
        st.plotly_chart(fig3, use_container_width=True)

    with t3:
        c1,c2 = st.columns(2)
        with c1:
            st.markdown("**BG/NBD Parameters**")
            st.dataframe(pd.DataFrame({
                'Parameter': ['r (purchase rate shape)','α (purchase rate scale)',
                              'a (churn shape)','b (churn scale)'],
                'Estimate':  [f"{bgf.params_['r']:.4f}", f"{bgf.params_['alpha']:.4f}",
                              f"{bgf.params_['a']:.4f}", f"{bgf.params_['b']:.4f}"],
                'Interpretation': [
                    'Higher → more homogeneous purchase rates',
                    'Scale of Gamma purchase rate distribution',
                    'Lower → customers more likely still active',
                    'Scale of Beta dropout distribution'],
            }), use_container_width=True)
        with c2:
            st.markdown("**Gamma-Gamma Parameters**")
            st.dataframe(pd.DataFrame({
                'Parameter':     ['p','q','v'],
                'Estimate':      [f"{ggf.params_['p']:.4f}",
                                  f"{ggf.params_['q']:.4f}",
                                  f"{ggf.params_['v']:.4f}"],
                'Interpretation':['Shape for individual transaction value',
                                  'Shape for cross-customer spend heterogeneity',
                                  'Scale of spend Gamma distribution'],
            }), use_container_width=True)

        st.markdown("**P(Alive) — Frequency × Recency Matrix**")
        T_avg  = float(summ['T'].mean())
        max_f  = min(int(summ['frequency'].max()), 15)
        max_r  = min(int(summ['recency'].max()), 104)
        f_vals = np.arange(0, max_f+1, dtype=float)
        r_vals = np.arange(0, max_r+1, max(1, max_r//40), dtype=float)
        F, R   = np.meshgrid(f_vals, r_vals)
        valid  = R <= T_avg
        Ff, Rf = F.flatten(), R.flatten()
        Tf     = np.full_like(Ff, T_avg)
        pa     = np.full(len(Ff), np.nan)
        vm     = valid.flatten()
        pa[vm] = bgf.conditional_probability_alive(Ff[vm], Rf[vm], Tf[vm])
        PA     = pa.reshape(F.shape)
        fig4   = px.imshow(PA, x=f_vals, y=r_vals, zmin=0, zmax=1,
                           color_continuous_scale='RdYlGn',
                           labels=dict(x='Repeat Purchases',y='Recency (weeks)',color='P(Alive)'),
                           title='P(Customer is Alive) — Frequency vs Recency Matrix')
        fig4.update_layout(**pl())
        st.plotly_chart(fig4, use_container_width=True)

        fig5 = px.histogram(summ, x='p_alive', nbins=50,
                            title='Distribution of P(Alive) Across All Customers',
                            labels={'p_alive':'P(Alive)'},
                            color_discrete_sequence=['#4ade80'])
        fig5.update_layout(**pl())
        st.plotly_chart(fig5, use_container_width=True)

    with t4:
        disp = summ[['Customer ID','frequency','recency','T','monetary_value',
                      'pred_purchases','pred_monetary','CLTV','p_alive','CLTV_Tier']]\
               .sort_values('CLTV', ascending=False).reset_index(drop=True)
        disp.columns = ['Customer ID','Repeat Freq','Recency (w)','Age (w)',
                        'Avg Txn £',f'Pred Purchases ({weeks}w)','Pred Avg Txn £',
                        'CLTV £','P(Alive)','Tier']
        st.dataframe(disp, use_container_width=True, height=480)
        st.download_button("⬇ Download CLTV Predictions",
                           disp.to_csv(index=False).encode(),
                           "cltv_predictions.csv","text/csv")

# ══════════════════════════════════════════════════════════════════════════════
# PAGE: CUSTOMER LOOKUP
# ══════════════════════════════════════════════════════════════════════════════
elif page == "🔎 Customer Lookup":
    grad("Customer Lookup")

    cust_ids = sorted(df['Customer ID'].unique().tolist())
    cid      = st.selectbox("Select Customer ID", cust_ids)
    cdf      = df[df['Customer ID'] == cid]
    latest   = df['InvoiceDate'].max()
    n_txn    = cdf['Invoice'].nunique()

    c1,c2,c3,c4 = st.columns(4)
    c1.metric("Total Spend",       fmt(cdf['Total'].sum()))
    c2.metric("Transactions",      f"{n_txn}")
    c3.metric("Days Since Last",   f"{(latest - cdf['InvoiceDate'].max()).days}")
    c4.metric("Avg Order Value",   fmt(cdf['Total'].sum() / n_txn))

    c1,c2 = st.columns(2)
    with c1:
        tl = cdf.groupby(cdf['InvoiceDate'].dt.date)['Total'].sum().reset_index()
        tl.columns = ['Date','Spend']
        fig = px.bar(tl, x='Date', y='Spend',
                     title=f'Purchase History — Customer {cid}',
                     color='Spend', color_continuous_scale='Purp')
        fig.update_layout(**pl(coloraxis_showscale=False))
        st.plotly_chart(fig, use_container_width=True)
    with c2:
        if 'Description' in df.columns:
            tp = cdf.groupby('Description')['Total'].sum().nlargest(10).reset_index()
            fig2 = px.pie(tp, values='Total', names='Description', hole=.45,
                          title='Top 10 Products by Spend',
                          color_discrete_sequence=px.colors.sequential.Purpor)
            fig2.update_traces(textposition='inside', textinfo='percent+label')
            fig2.update_layout(**pl(showlegend=False))
            st.plotly_chart(fig2, use_container_width=True)

    st.markdown("---")
    st.markdown("### CLTV Projection")

    bgf_m = st.session_state.get('bgf')
    ggf_m = st.session_state.get('ggf')

    if bgf_m is None:
        callout("Run the <b>CLTV Prediction</b> page first to fit the models, "
                "then return here for individual projections.")
    else:
        pw        = st.slider("Projection horizon (weeks)", 4, 104, 24, key='pw')
        recency_c = (cdf['InvoiceDate'].max() - cdf['InvoiceDate'].min()).days / 7
        T_c       = (latest - cdf['InvoiceDate'].min()).days / 7
        freq_c    = n_txn - 1
        mon_c     = float(cdf['Total'].mean())

        try:
            pa_c = float(bgf_m.conditional_probability_alive(freq_c, recency_c, T_c))
            pp_c = float(bgf_m.conditional_expected_number_of_purchases_up_to_time(
                         pw, freq_c, recency_c, T_c))
            if freq_c > 0:
                pm_c = float(ggf_m.conditional_expected_average_profit(freq_c, mon_c))
            else:
                pm_c = float(st.session_state['summ']['monetary_value'].mean())
            cltv_c = pp_c * pm_c

            c1,c2,c3,c4 = st.columns(4)
            c1.metric("P(Alive)",                f"{pa_c:.1%}")
            c2.metric(f"Pred Purchases ({pw}w)", f"{pp_c:.3f}")
            c3.metric("Pred Avg Txn Value",      fmt(pm_c))
            c4.metric(f"Predicted CLTV ({pw}w)", fmt(cltv_c))

            ww    = np.arange(1, 105)
            curve = [bgf_m.conditional_expected_number_of_purchases_up_to_time(
                         w, freq_c, recency_c, T_c) * pm_c for w in ww]
            fig3 = go.Figure()
            fig3.add_trace(go.Scatter(x=ww, y=curve, mode='lines',
                line=dict(color='#7c83fd',width=2.5),
                fill='tozeroy', fillcolor='rgba(124,131,253,.12)',
                name='Cumulative CLTV'))
            fig3.add_vline(x=pw, line_dash='dash', line_color='#4ade80',
                           annotation_text=f"Week {pw}: {fmt(curve[pw-1])}",
                           annotation_font_color='#4ade80')
            fig3.update_layout(**pl(title=f'Customer {cid} — CLTV Curve',
                                    xaxis_title='Weeks',
                                    yaxis_title='Cumulative CLTV (£)'))
            st.plotly_chart(fig3, use_container_width=True)

            rfm_l = get_rfm(KEY, df)
            row_l = rfm_l.loc[rfm_l['Customer ID']==cid, 'Segment']
            if len(row_l):
                seg_name = row_l.iloc[0]
                color    = SEG_COLORS.get(seg_name,'#9ca3af')
                seg_df   = st.session_state['summ'].merge(
                               rfm_l[['Customer ID','Segment']], on='Customer ID')
                seg_avg  = seg_df.loc[seg_df['Segment']==seg_name,'CLTV'].mean()
                callout(f"Segment: <b style='color:{color}'>"
                        f"{seg_name.replace('_',' ').title()}</b> &nbsp;·&nbsp; "
                        f"This customer CLTV <b>{fmt(cltv_c)}</b> vs segment avg "
                        f"<b>{fmt(seg_avg)}</b>")
        except Exception as e:
            st.warning(f"Could not compute projection: {e}")

# ══════════════════════════════════════════════════════════════════════════════
# PAGE: BUSINESS INSIGHTS
# ══════════════════════════════════════════════════════════════════════════════
elif page == "💼 Business Insights":
    grad("Business Insights")

    with st.spinner("Computing cohorts & forecasts…"):
        rfm    = get_rfm(KEY, df)
        cohort = get_cohorts(KEY, df)
        try:
            summ, bgf, ggf = get_cltv(KEY + "52", df, 52)
            has_cltv = True
            st.session_state.update(bgf=bgf, ggf=ggf, summ=summ, cltv_weeks=52)
        except Exception:
            has_cltv = False

    st.markdown("### Cohort Retention Analysis")
    callout("Each row = customers who made their <b>first purchase</b> in that month. "
            "Columns show % still active N months later. "
            "Darker = better retention.")
    cohort_str = cohort.copy()
    cohort_str.index   = cohort_str.index.astype(str)
    cohort_str.columns = [str(c) for c in cohort_str.columns]
    fig = px.imshow(cohort_str, text_auto='.0f', aspect='auto',
                    color_continuous_scale='Purp', zmin=0, zmax=100,
                    labels=dict(x='Months Since First Purchase',
                                y='Acquisition Cohort',
                                color='Retention %'),
                    title='Customer Cohort Retention (%) — Month 0 anchored at 100%')
    fig.update_layout(**pl(height=520))
    st.plotly_chart(fig, use_container_width=True)

    if not has_cltv:
        st.warning("CLTV model unavailable — insufficient data.")
        st.stop()

    st.markdown("### 52-Week Revenue Forecast")
    seg_cltv = summ.merge(rfm[['Customer ID','Segment']], on='Customer ID', how='left')
    seg_rev  = seg_cltv.groupby('Segment')['CLTV'].sum().sort_values(ascending=False).reset_index()

    c1,c2 = st.columns(2)
    with c1:
        fig2 = px.bar(seg_rev, x='CLTV', y='Segment', orientation='h',
                      title='Projected CLTV Revenue by Segment (52 weeks)',
                      color='CLTV', color_continuous_scale='Purp',
                      text=[fmt(v) for v in seg_rev['CLTV']])
        fig2.update_traces(textposition='outside')
        fig2.update_layout(**pl(coloraxis_showscale=False,
                                yaxis=dict(autorange='reversed',gridcolor='#252840')))
        st.plotly_chart(fig2, use_container_width=True)
    with c2:
        alive_seg = seg_cltv.groupby('Segment')['p_alive'].mean()\
                    .sort_values(ascending=False).reset_index()
        fig3 = px.bar(alive_seg, x='p_alive', y='Segment', orientation='h',
                      title='Avg P(Alive) by RFM Segment',
                      color='p_alive', color_continuous_scale='RdYlGn',
                      text=[f"{v:.1%}" for v in alive_seg['p_alive']])
        fig3.update_traces(textposition='outside')
        fig3.update_layout(**pl(coloraxis_showscale=False,
                                xaxis=dict(range=[0,1.1],gridcolor='#252840'),
                                yaxis=dict(autorange='reversed',gridcolor='#252840')))
        st.plotly_chart(fig3, use_container_width=True)

    st.markdown("### Portfolio CLTV at Multiple Horizons")
    horizon_rows = []
    for h in [4, 8, 12, 24, 52]:
        try:
            s_h, _, _ = get_cltv(KEY + str(h), df, h)
            horizon_rows.append({'Horizon': f'{h}w', 'Weeks': h,
                                  'Total CLTV': s_h['CLTV'].sum()})
        except Exception:
            pass
    if horizon_rows:
        hdf  = pd.DataFrame(horizon_rows)
        fig4 = px.bar(hdf, x='Horizon', y='Total CLTV',
                      title='Total Portfolio CLTV at Different Forecast Horizons',
                      color='Total CLTV', color_continuous_scale='Purp',
                      text=[fmt(v) for v in hdf['Total CLTV']])
        fig4.update_traces(textposition='outside')
        fig4.update_layout(**pl(coloraxis_showscale=False))
        st.plotly_chart(fig4, use_container_width=True)

    st.markdown("### Segment Strategy Playbook")
    seg_counts  = rfm['Segment'].value_counts()
    seg_rev_map = seg_rev.set_index('Segment')['CLTV'].to_dict()
    cols        = st.columns(2)
    for i,(seg,(icon,desc,action)) in enumerate(SEG_META.items()):
        n     = int(seg_counts.get(seg, 0))
        rev_s = seg_rev_map.get(seg, 0.0)
        if n == 0: continue
        color = SEG_COLORS.get(seg,'#9ca3af')
        with cols[i%2]:
            st.markdown(f"""
            <div class='seg-card'>
              <div style='display:flex;align-items:center;justify-content:space-between;margin-bottom:8px'>
                <div style='display:flex;align-items:center;gap:8px'>
                  <span style='font-size:1.4rem'>{icon}</span>
                  <span style='font-weight:700;color:{color}'>{seg.replace('_',' ').title()}</span>
                </div>
                <div style='text-align:right'>
                  <div style='color:#94a3b8;font-size:.75rem'>{n:,} customers</div>
                  <div style='color:{color};font-size:.8rem;font-weight:600'>{fmt(rev_s)} proj.</div>
                </div>
              </div>
              <div style='color:#94a3b8;font-size:.82rem;margin-bottom:5px'>{desc}</div>
              <div style='background:rgba(124,131,253,.1);border-radius:6px;
                          padding:5px 10px;color:#a5b4fc;font-size:.8rem;font-weight:500'>
                ▶ {action}
              </div>
            </div>""", unsafe_allow_html=True)
