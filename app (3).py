import streamlit as st
import pandas as pd
import numpy as np
import re
import io
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from collections import Counter
import warnings
warnings.filterwarnings("ignore")

st.set_page_config(page_title="FeedbackLens · AI Feature Clustering", page_icon="🔬", layout="wide")

st.markdown("""
<style>
.stApp{background:#0f1117;color:#e2e8f0}
.main .block-container{padding-top:1.5rem;max-width:1300px}
[data-testid="stSidebar"]{background:#1a1d2e;border-right:1px solid #2d3748}
.metric-card{background:linear-gradient(135deg,#1e2433,#252d3d);border:1px solid #2d3748;border-radius:12px;padding:1.2rem 1.4rem;text-align:center}
.metric-num{font-size:2.2rem;font-weight:800;color:#667eea}
.metric-label{font-size:0.8rem;color:#94a3b8;text-transform:uppercase;letter-spacing:.08em;margin-top:.2rem}
.section-header{font-size:1.2rem;font-weight:700;color:#e2e8f0;border-left:4px solid #667eea;padding-left:.75rem;margin:1.5rem 0 1rem}
.cluster-card{background:#1a1d2e;border-radius:10px;padding:1.2rem;border:1px solid #2d3748;margin-bottom:.8rem}
.feature-box{background:linear-gradient(135deg,#1e2a1e,#1a2433);border:1px solid #4ade80;border-radius:10px;padding:1rem 1.3rem;margin:.5rem 0}
.pill{display:inline-block;padding:3px 12px;border-radius:20px;font-size:.75rem;font-weight:600;background:#2d3748;color:#a78bfa;margin:2px}
.info-box{background:#1e2433;border-left:4px solid #667eea;border-radius:0 8px 8px 0;padding:.8rem 1rem;color:#94a3b8;font-size:.85rem}
[data-testid="stFileUploadDropzone"]{background:#1a1d2e !important;border:2px dashed #2d3748 !important;border-radius:12px !important}
.stButton>button{background:linear-gradient(135deg,#667eea,#764ba2)!important;color:white!important;font-weight:700!important;border:none!important;border-radius:8px!important}
#MainMenu{visibility:hidden}footer{visibility:hidden}
</style>
""", unsafe_allow_html=True)

STOPWORDS = set(["the","a","an","and","or","is","it","in","on","to","for","of","with","this","that",
    "was","are","be","i","my","me","we","our","you","your","but","if","at","by","from","have",
    "has","had","not","so","as","do","did","its","just","very","also","they","their","there",
    "been","more","which","when","no","would","could","one","all","can","will","about","what",
    "how","than","then","some","any","up","out","into","only","get","got","too","ive","im","id",
    "he","she","his","her","them","were","well","am","being","us","like","use","used","really",
    "much","even","after","over","make","made","good","great","love","nice","best"])

CLUSTER_COLORS = ["#667eea","#f093fb","#4ade80","#fb923c","#38bdf8","#f472b6","#a78bfa","#34d399"]

def clean_text(text):
    if not isinstance(text, str): return ""
    text = text.lower()
    text = re.sub(r"http\S+|www\S+", "", text)
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return " ".join(w for w in text.split() if w not in STOPWORDS and len(w) > 2)

def sentiment_score(rating):
    try:
        r = float(rating)
        return "Positive" if r >= 4 else ("Neutral" if r >= 3 else "Negative")
    except: return "Neutral"

def get_top_keywords(texts, n=8):
    freq = Counter(" ".join(texts).split())
    return [w for w, _ in freq.most_common(n) if len(w) > 3]

THEMES = {
    "storage":  ("💾 Storage & Memory",  {"storage","memory","card","sandisk","gb","space"}, "Expand storage tiers, file manager, compression tools"),
    "scent":    ("🌸 Scent & Fragrance", {"scent","smell","fragrance","odor","fresh","deodorant"}, "Expand scent variety, customisable fragrance profiles"),
    "skin":     ("🧴 Skin Care",         {"skin","sensitive","rash","natural","organic"}, "Launch sensitive-skin line, dermatologist certifications"),
    "price":    ("💰 Pricing & Value",   {"price","expensive","cheap","cost","worth","value"}, "Bundle deals, subscription tiers, loyalty programme"),
    "taste":    ("🍨 Taste & Flavour",   {"taste","flavor","sweet","creamy","gelato"}, "New seasonal flavours, customisable ingredients"),
    "app":      ("📱 App & Interface",   {"app","interface","button","screen","navigation","install"}, "UI overhaul, intuitive navigation, onboarding flow"),
    "quality":  ("💎 Product Quality",  {"quality","poor","break","durable","flimsy"}, "Improved QC pipeline, durability testing, warranty"),
    "default":  ("💬 General Feedback", {}, "Review feedback for actionable micro-improvements"),
}

def classify_theme(keywords):
    best, best_s = "default", 0
    for th, (_, tkws, _) in THEMES.items():
        if th == "default": continue
        s = sum(1 for kw in keywords if any(t in kw for t in tkws))
        if s > best_s: best_s, best = s, th
    return best

def find_best_k(X, max_k=8):
    scores = []
    for k in range(2, min(max_k + 1, X.shape[0] // 3)):
        km = KMeans(n_clusters=k, random_state=42, n_init=10)
        labels = km.fit_predict(X)
        try:
            s = silhouette_score(X, labels, sample_size=min(500, X.shape[0]))
            scores.append((k, s))
        except: pass
    return max(scores, key=lambda x: x[1])[0] if scores else 3

# ─── Sidebar ──────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("<div style='text-align:center;padding:1rem 0'><div style='font-size:2.5rem'>🔬</div><div style='font-size:1.3rem;font-weight:800;color:#e2e8f0'>FeedbackLens</div><div style='font-size:.78rem;color:#94a3b8'>AI Feature Clustering Engine</div></div>", unsafe_allow_html=True)
    st.divider()
    st.markdown("**📂 Upload Feedback Data**")
    uploaded_file = st.file_uploader("CSV or Excel", type=["csv","xlsx","xls"], label_visibility="collapsed")
    st.divider()
    st.markdown("**⚙️ Clustering Settings**")
    auto_k = st.checkbox("Auto-detect clusters (Silhouette)", value=True)
    n_clusters = st.slider("Number of clusters", 2, 10, 5) if not auto_k else None

# ─── Header ──────────────────────────────────────────────────────────────────
st.markdown("<div style='margin-bottom:.5rem'><span style='font-size:2rem;font-weight:900;color:#e2e8f0'>Customer Feedback</span><span style='font-size:2rem;font-weight:900;color:#a78bfa'> Clustering</span></div><div style='color:#94a3b8;font-size:.9rem'>Upload multi-channel customer feedback → AI cleans & clusters → Feature improvement recommendations</div>", unsafe_allow_html=True)

# ─── Load data ────────────────────────────────────────────────────────────────
DEFAULT_PATH = "customer_feedback_master__1_.xlsx"
df_raw = None
if uploaded_file:
    try:
        df_raw = pd.read_csv(uploaded_file) if uploaded_file.name.endswith(".csv") else pd.read_excel(uploaded_file)
        st.success(f"✅ Loaded **{len(df_raw):,}** rows from **{uploaded_file.name}**")
    except Exception as e:
        st.error(f"Error: {e}")
else:
    try:
        df_raw = pd.read_excel(DEFAULT_PATH)
        st.markdown("<div class='info-box'>📌 Using pre-loaded dataset (547 entries). Upload your own in the sidebar.</div>", unsafe_allow_html=True)
    except:
        st.warning("Please upload a feedback file to begin.")
        st.stop()

if df_raw is None: st.stop()

# Find text column
TEXT_COL = next((c for c in df_raw.columns if "feedback" in c.lower() and "text" in c.lower()), None)
if not TEXT_COL:
    TEXT_COL = next((c for c in df_raw.columns if df_raw[c].dtype == object and df_raw[c].str.len().mean() > 30), None)
if not TEXT_COL:
    st.error("Could not find a text column.")
    st.stop()

df = df_raw.copy()
df.rename(columns={TEXT_COL: "Feedback Text"}, inplace=True)
for col in ["Source","Product","Brand","Category","Rating","Date"]:
    if col not in df.columns: df[col] = "Unknown"

st.markdown("")
run_btn = st.button("🚀 Run AI Analysis Pipeline", use_container_width=True)

if not run_btn and "results" not in st.session_state:
    st.markdown("---")
    st.markdown("### 📖 How This Works")
    cols_hw = st.columns(4)
    for col, (step, title, desc) in zip(cols_hw, [
        ("1️⃣","Data Ingestion","Load from CSV/Excel. Multi-source support."),
        ("2️⃣","Text Cleaning","Remove noise, stop-words, URLs."),
        ("3️⃣","ML Clustering","TF-IDF + K-Means with Silhouette scoring."),
        ("4️⃣","Feature Insights","Theme labelling & recommendations."),
    ]):
        with col:
            st.markdown(f"<div class='cluster-card' style='text-align:center'><div style='font-size:1.8rem'>{step}</div><div style='font-weight:700;color:#a78bfa;margin:.4rem 0'>{title}</div><div style='font-size:.8rem;color:#94a3b8'>{desc}</div></div>", unsafe_allow_html=True)
    st.stop()

if run_btn or "results" in st.session_state:
    if run_btn:
        df_work = df.dropna(subset=["Feedback Text"]).copy().reset_index(drop=True)
        total_raw = len(df_raw)
        df_work["Sentiment"] = df_work["Rating"].apply(sentiment_score)
        df_work["Cleaned Text"] = df_work["Feedback Text"].apply(clean_text)
        df_work = df_work[df_work["Cleaned Text"].str.len() > 10].reset_index(drop=True)
        total_cleaned = len(df_work)
        nulls_removed = total_raw - total_cleaned

        vec = TfidfVectorizer(max_features=500, ngram_range=(1,2), min_df=2)
        X = vec.fit_transform(df_work["Cleaned Text"])

        best_k = find_best_k(X) if auto_k else n_clusters
        km = KMeans(n_clusters=best_k, random_state=42, n_init=15)
        df_work["Cluster"] = km.fit_predict(X)

        try: sil = silhouette_score(X, df_work["Cluster"], sample_size=min(500, len(df_work)))
        except: sil = 0.0

        pca = PCA(n_components=2, random_state=42)
        coords = pca.fit_transform(X.toarray())
        df_work["PCA_X"] = coords[:,0]; df_work["PCA_Y"] = coords[:,1]

        cluster_info = {}
        for c in sorted(df_work["Cluster"].unique()):
            mask = df_work["Cluster"] == c
            kws = get_top_keywords(df_work.loc[mask,"Cleaned Text"].tolist())
            th_key = classify_theme(kws)
            tl, _, sug = THEMES[th_key]
            cluster_info[c] = {
                "count": int(mask.sum()),
                "keywords": kws[:8],
                "theme": tl, "suggestion": sug,
                "sentiments": df_work.loc[mask,"Sentiment"].value_counts().to_dict(),
                "sources": df_work.loc[mask,"Source"].value_counts().to_dict(),
                "samples": df_work.loc[mask,"Feedback Text"].head(3).tolist()
            }
        st.session_state["results"] = dict(df_work=df_work, cluster_info=cluster_info, best_k=best_k,
            sil=sil, total_raw=total_raw, total_cleaned=total_cleaned, nulls_removed=nulls_removed)

    res = st.session_state["results"]
    df_work = res["df_work"]; cluster_info = res["cluster_info"]
    best_k = res["best_k"]; sil = res["sil"]

    # Metrics
    st.markdown("---")
    m_cols = st.columns(5)
    for col, (val, lbl) in zip(m_cols, [(res["total_raw"],"Total Feedback"),(res["total_cleaned"],"After Cleaning"),
            (res["nulls_removed"],"Nulls Removed"),(best_k,"Clusters Found"),(f"{sil:.2f}","Silhouette Score")]):
        with col:
            st.markdown(f"<div class='metric-card'><div class='metric-num'>{val}</div><div class='metric-label'>{lbl}</div></div>", unsafe_allow_html=True)

    # Charts
    st.markdown("<div class='section-header'>📊 Data Quality Overview</div>", unsafe_allow_html=True)
    c1, c2 = st.columns([1,2])
    with c1:
        fig, ax = plt.subplots(figsize=(4,4), facecolor="#1a1d2e")
        ax.set_facecolor("#1a1d2e")
        sent = df_work["Sentiment"].value_counts()
        ax.pie(sent.values, labels=sent.index, colors=["#4ade80","#fbbf24","#f87171"][:len(sent)],
               autopct="%1.0f%%", textprops={"color":"#e2e8f0","fontsize":10},
               wedgeprops={"linewidth":2,"edgecolor":"#0f1117"})
        ax.set_title("Sentiment Distribution", color="#e2e8f0", fontweight="bold")
        plt.tight_layout(); st.pyplot(fig, use_container_width=True); plt.close(fig)
    with c2:
        fig, ax = plt.subplots(figsize=(7,3.5), facecolor="#1a1d2e")
        ax.set_facecolor("#1a1d2e")
        src = df_work["Source"].value_counts()
        ax.barh(src.index, src.values, color=["#667eea","#f093fb","#4ade80","#fb923c","#38bdf8"][:len(src)])
        ax.tick_params(colors="#94a3b8"); ax.spines[['top','right','bottom','left']].set_color("#2d3748")
        ax.set_title("Feedback by Source", color="#e2e8f0", fontweight="bold")
        plt.tight_layout(); st.pyplot(fig, use_container_width=True); plt.close(fig)

    st.markdown("<div class='section-header'>🗺️ Cluster Visualisation (PCA 2D)</div>", unsafe_allow_html=True)
    fig, axes = plt.subplots(1,2,figsize=(13,5),facecolor="#0f1117")
    for ax in axes: ax.set_facecolor("#1a1d2e"); ax.tick_params(colors="#94a3b8"); ax.spines[['top','right','bottom','left']].set_color("#2d3748")
    for c in sorted(df_work["Cluster"].unique()):
        mask = df_work["Cluster"]==c
        axes[0].scatter(df_work.loc[mask,"PCA_X"], df_work.loc[mask,"PCA_Y"],
                       c=CLUSTER_COLORS[c%len(CLUSTER_COLORS)], label=f"C{c}", alpha=.7, s=20)
    axes[0].legend(facecolor="#1a1d2e",labelcolor="#e2e8f0",fontsize=8,edgecolor="#2d3748")
    axes[0].set_title("Cluster Scatter (PCA 2D)", color="#e2e8f0",fontweight="bold")
    csz = df_work["Cluster"].value_counts().sort_index()
    bars = axes[1].bar([f"C{c}" for c in csz.index], csz.values,
                      color=[CLUSTER_COLORS[c%len(CLUSTER_COLORS)] for c in csz.index], width=.6)
    for bar, v in zip(bars, csz.values):
        axes[1].text(bar.get_x()+bar.get_width()/2, v+1, str(v), ha="center",color="#e2e8f0",fontsize=9,fontweight="bold")
    axes[1].set_title("Cluster Sizes", color="#e2e8f0",fontweight="bold"); axes[1].set_ylabel("Count",color="#94a3b8")
    plt.tight_layout(); st.pyplot(fig, use_container_width=True); plt.close(fig)

    # Cluster deep-dives
    st.markdown("<div class='section-header'>🔍 Cluster Deep-Dive & Feature Suggestions</div>", unsafe_allow_html=True)
    for c in sorted(cluster_info.keys()):
        info = cluster_info[c]
        col_c = CLUSTER_COLORS[c%len(CLUSTER_COLORS)]
        with st.expander(f"Cluster {c} — {info['theme']} ({info['count']} entries)", expanded=(c<2)):
            l, r = st.columns([3,2])
            with l:
                kw_html = " ".join(f"<span class='pill'>{kw}</span>" for kw in info["keywords"])
                st.markdown(f"**🔑 Keywords:** {kw_html}", unsafe_allow_html=True)
                for sample in info["samples"]:
                    st.markdown(f"<div style='background:#252d3d;border-left:3px solid {col_c};padding:.6rem .8rem;border-radius:0 6px 6px 0;margin:.3rem 0;font-size:.82rem;color:#94a3b8'>\"{sample[:200]}{'...' if len(sample)>200 else ''}\"</div>", unsafe_allow_html=True)
            with r:
                sent = info["sentiments"]
                fig, ax = plt.subplots(figsize=(3.5,2.2),facecolor="#1a1d2e")
                ax.set_facecolor("#1a1d2e"); ax.tick_params(colors="#94a3b8")
                ax.spines[['top','right','bottom','left']].set_color("#2d3748")
                sc = {"Positive":"#4ade80","Neutral":"#fbbf24","Negative":"#f87171"}
                ax.bar(list(sent.keys()), list(sent.values()), color=[sc.get(s,"#94a3b8") for s in sent.keys()], width=.5)
                ax.set_title("Sentiment", color="#e2e8f0", fontsize=9)
                plt.tight_layout(); st.pyplot(fig, use_container_width=True); plt.close(fig)
                for src, cnt in info["sources"].items():
                    st.markdown(f"<span class='pill'>{src}: {cnt}</span>", unsafe_allow_html=True)
            st.markdown(f"<div class='feature-box'><div style='font-weight:700;color:#4ade80'>💡 Feature Recommendation</div><div style='color:#94a3b8;font-size:.85rem;margin-top:.3rem'>{info['suggestion']}</div></div>", unsafe_allow_html=True)

    # Priority matrix
    st.markdown("<div class='section-header'>🎯 Feature Priority Matrix</div>", unsafe_allow_html=True)
    pdata = []
    for c, info in cluster_info.items():
        neg_pct = info["sentiments"].get("Negative",0)/max(info["count"],1)*100
        pdata.append({"Cluster":f"C{c}","Theme":info["theme"],"Count":info["count"],
                      "Neg %":f"{neg_pct:.0f}%","Priority":round(info["count"]*(1+neg_pct/100)),
                      "Recommendation":info["suggestion"][:70]+"..."})
    st.dataframe(pd.DataFrame(pdata).sort_values("Priority",ascending=False), use_container_width=True, hide_index=True)

    # Export
    st.markdown("<div class='section-header'>⬇️ Export Results</div>", unsafe_allow_html=True)
    export_cols = [c for c in ["Feedback Text","Source","Brand","Rating","Sentiment","Cluster","Cleaned Text"] if c in df_work.columns]
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as w:
        df_work[export_cols].to_excel(w, sheet_name="Clustered Feedback", index=False)
    buf.seek(0)
    c1, c2 = st.columns(2)
    with c1:
        st.download_button("⬇️ Download Excel", buf, "feedback_clusters.xlsx",
            "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet", use_container_width=True)
    with c2:
        st.download_button("⬇️ Download CSV", df_work[export_cols].to_csv(index=False),
            "feedback_clusters.csv", "text/csv", use_container_width=True)
