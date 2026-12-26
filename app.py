"""
Advanced Data Analysis aur Machine Learning App

Chalane ka tarika:
    pip install -r requirements.txt
    streamlit run app.py
    streamlit run app.py --theme.primaryColor="#6366f1"
"""
import csv
import html
import io
import pickle
import re

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.ensemble import (GradientBoostingClassifier, GradientBoostingRegressor,
                              RandomForestClassifier, RandomForestRegressor)
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score, mean_absolute_error,
                             mean_squared_error, r2_score, silhouette_score)
from sklearn.model_selection import KFold, StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder, StandardScaler

st.set_page_config(page_title="Data Studio", page_icon="🚀", layout="wide")

PALETTE = ["#6366f1", "#ec4899", "#14b8a6", "#f59e0b", "#8b5cf6", "#0ea5e9", "#22c55e", "#ef4444"]
px.defaults.color_discrete_sequence = PALETTE
MAX_PLOT_ROWS = 5000
MAX_TRAIN_ROWS = 20000

CSS = """
<style>
.block-container {padding-top: 4rem;}
.hero {
    padding: 1.6rem 2rem; border-radius: 18px; margin-bottom: 1.2rem; color: #fff;
    background: linear-gradient(120deg, #4f46e5 0%, #7c3aed 50%, #db2777 100%);
    box-shadow: 0 10px 30px rgba(99,102,241,.30);
}
.hero h1 {color: #fff; font-size: 1.9rem; margin: 0; padding: 0;}
.hero p {margin: .35rem 0 0; opacity: .92;}
[data-testid="stMetric"] {
    background: linear-gradient(145deg, rgba(99,102,241,.12), rgba(236,72,153,.07));
    border: 1px solid rgba(99,102,241,.28); border-radius: 14px; padding: .8rem 1rem;
}
.card {
    border: 1px solid rgba(99,102,241,.28); border-radius: 14px; padding: 1.1rem 1.3rem;
    background: rgba(99,102,241,.06); height: 100%;
}
.card h4 {margin: 0 0 .4rem; padding: 0;}
.stTabs [data-baseweb="tab-list"] {gap: .4rem; flex-wrap: wrap;}
.stTabs [role="tab"] {padding: .4rem 1rem !important; border-radius: 10px 10px 0 0;}
.stTabs [role="tab"][aria-selected="true"] {background: rgba(99,102,241,.14);}
</style>
"""


# ───────────────────────────── Helper functions ─────────────────────────────
def num_columns(df):
    return df.select_dtypes(include=[np.number]).columns.tolist()


def date_columns(df):
    return df.select_dtypes(include=["datetime", "datetimetz"]).columns.tolist()


def cat_columns(df):
    """Jo na number hai na date, wo categorical hai (pandas 2 aur 3 dono par chalta hai)"""
    skip = set(num_columns(df)) | set(date_columns(df))
    return [c for c in df.columns if c not in skip]


def show(data, **kwargs):
    """Mixed type wale columns ko text banakar dikhao, taaki Arrow error na aaye"""
    out = data.copy()
    for c in out.columns:
        if out[c].dtype == object:
            out[c] = out[c].map(lambda v: "" if pd.api.types.is_scalar(v) and pd.isna(v) else str(v))
    st.dataframe(out, width="stretch", **kwargs)


def plot(fig, height=420):
    fig.update_layout(height=height, margin=dict(l=10, r=10, t=50, b=10))
    st.plotly_chart(fig, width="stretch")


def sample(df, n=MAX_PLOT_ROWS):
    return df if len(df) <= n else df.sample(n, random_state=42)


def outlier_bounds(series):
    q1, q3 = series.quantile(0.25), series.quantile(0.75)
    iqr = q3 - q1
    return q1 - 1.5 * iqr, q3 + 1.5 * iqr


def tidy_frame(df):
    """Column names saaf aur unique karo, aur inf ko missing maano"""
    names, seen = [], set()
    for i, col in enumerate(df.columns):
        base = str(col).strip() or f"column_{i + 1}"
        name, k = base, 1
        while name in seen:
            name, k = f"{base}_{k}", k + 1
        seen.add(name)
        names.append(name)
    df.columns = names
    return df.replace([np.inf, -np.inf], np.nan).reset_index(drop=True)


@st.cache_data(show_spinner="File read ho rahi hai…")
def load_file(content, filename):
    if filename.lower().endswith(".xlsx"):
        return tidy_frame(pd.read_excel(io.BytesIO(content)))

    encodings = ["utf-16"] if content[:2] in (b"\xff\xfe", b"\xfe\xff") else ["utf-8-sig", "cp1252", "latin-1"]
    for enc in encodings:
        try:
            text = content.decode(enc)
            break
        except UnicodeDecodeError:
            continue
    else:
        raise ValueError("File ki encoding pehchani nahi ja saki")

    try:
        sep = csv.Sniffer().sniff(text[:20000].split("\n")[0], delimiters=",;\t|").delimiter
    except csv.Error:
        sep = ","
    return tidy_frame(pd.read_csv(io.StringIO(text), sep=sep, low_memory=False))


@st.cache_data
def demo_data():
    rng = np.random.default_rng(7)
    n = 500
    age = rng.integers(21, 60, n).astype(float)
    exp = np.clip(age - 21 - rng.integers(0, 6, n), 0, None)
    salary = 30000 + exp * 2200 + rng.normal(0, 8000, n)
    city = rng.choice(["Delhi", "Mumbai", "Pune", "Bengaluru"], n)
    score = rng.normal(70, 12, n).round(1)
    odds = (salary - salary.mean()) / salary.std() + (score - 70) / 12
    promoted = np.where(odds + rng.normal(0, 0.8, n) > 0.5, "Haan", "Nahi")
    df = pd.DataFrame({"age": age, "experience": exp, "salary": salary.round(), "city": city,
                       "score": score, "promoted": promoted})
    df.loc[rng.choice(n, 25, replace=False), "age"] = np.nan
    df.loc[rng.choice(n, 18, replace=False), "city"] = None
    df.loc[rng.choice(n, 6, replace=False), "salary"] *= 3
    return pd.concat([df, df.iloc[:5]], ignore_index=True)


# ───────────────────────────── State management ─────────────────────────────
def init_dataset(df, signature):
    st.session_state.update(sig=signature, raw=df, df=df.copy(), history=[], ver=0, ml=None, clusters=None)


def apply_change(label, new_df):
    """Cleaning ka change save karo (rerun ke baad bhi rahega)"""
    if new_df.empty or new_df.shape[1] == 0:
        st.error("Is change se poora data hat jayega, isliye apply nahi kiya gaya.")
        return
    ss = st.session_state
    ss.history = (ss.history + [(label, ss.df)])[-10:]
    ss.df = new_df.reset_index(drop=True)
    ss.ver += 1
    ss.flash = label
    st.rerun()


def key(name):
    """Data badalne par widgets reset hon, taaki purane columns se error na aaye"""
    return f"{name}_{st.session_state.ver}"


def sidebar_filters(df):
    st.sidebar.subheader("🎛️ Dynamic Filters")
    chosen = st.sidebar.multiselect("Filter wale columns", num_columns(df) + cat_columns(df), key=key("filter_cols"))
    mask = pd.Series(True, index=df.index)
    for col in chosen:
        s = df[col]
        if col in num_columns(df):
            lo, hi = s.min(), s.max()
            if pd.isna(lo) or lo == hi:
                st.sidebar.caption(f"{col}: sirf ek hi value hai")
                continue
            lo, hi = float(lo), float(hi)
            a, b = st.sidebar.slider(col, lo, hi, (lo, hi), key=key(f"flt_{col}"))
            if (a, b) != (lo, hi):
                mask &= s.between(a, b)
        else:
            text = s.astype(str).where(s.notna(), "(Khali)")
            picked = st.sidebar.multiselect(col, sorted(text.unique())[:500], key=key(f"flt_{col}"))
            if picked:
                mask &= text.isin(picked)
    view = df[mask]
    if view.empty:
        st.sidebar.warning("Filter se koi row nahi mili, poora data dikhaya ja raha hai.")
        return df
    if len(view) < len(df):
        st.sidebar.info(f"{len(view):,} / {len(df):,} rows select hui")
    return view


# ───────────────────────────── Tab: Overview ─────────────────────────────
def column_info(df):
    return pd.DataFrame({
        "Column": df.columns,
        "Type": [str(t) for t in df.dtypes],
        "Non-Null": df.count().to_numpy(),
        "Null": df.isna().sum().to_numpy(),
        "Unique": [df[c].nunique() for c in df.columns],
    })


def insights(df):
    notes = []
    dup = int(df.duplicated().sum())
    if dup:
        notes.append(f"🔁 {dup} duplicate rows hain")
    for c in df.columns:
        miss = df[c].isna().mean()
        if miss > 0.3:
            notes.append(f"❌ `{c}` mein {miss:.0%} values khali hain")
        if df[c].nunique(dropna=True) <= 1:
            notes.append(f"⚪ `{c}` mein sirf ek hi value hai")
    for c in num_columns(df):
        skew = df[c].skew()
        if pd.notna(skew) and abs(skew) > 2:
            notes.append(f"📐 `{c}` bahut skewed hai: {skew:.1f}")
    nums = num_columns(df)[:40]
    if len(nums) > 1:
        corr = df[nums].corr().abs()
        for i, a in enumerate(nums):
            for b in nums[i + 1:]:
                if corr.loc[a, b] > 0.9:
                    notes.append(f"🔗 `{a}` aur `{b}` lagbhag ek jaisi information dete hain ({corr.loc[a, b]:.2f})")
    return notes


def tab_overview(df):
    total = df.size or 1
    missing = int(df.isna().sum().sum())
    dup = int(df.duplicated().sum())
    quality = max(0.0, 100 * (1 - missing / total - dup / max(len(df), 1)))

    cols = st.columns(5)
    cols[0].metric("Rows", f"{len(df):,}")
    cols[1].metric("Columns", df.shape[1])
    cols[2].metric("Missing Values", f"{missing:,}")
    cols[3].metric("Duplicates", f"{dup:,}")
    cols[4].metric("Data Quality", f"{quality:.1f}%")

    found = insights(df)
    with st.expander(f"💡 Smart Insights ({len(found)})", expanded=bool(found)):
        st.markdown("\n".join(f"- {n}" for n in found[:15]) if found else "✅ Koi badi problem nahi mili.")

    left, right = st.columns([3, 2])
    with left:
        st.subheader("📋 Data Preview")
        show(df.head(100), height=380)
    with right:
        st.subheader("📊 Column Info")
        show(column_info(df), height=380, hide_index=True)

    st.subheader("📉 Descriptive Statistics")
    show(df.describe(include="all").transpose().astype(object))


# ───────────────────────────── Tab: Analysis ─────────────────────────────
def tab_analysis(df):
    nums, cats = num_columns(df), cat_columns(df)

    if nums:
        st.subheader("🔢 Numerical Columns")
        col = st.selectbox("Column chunein", nums, key=key("an_num"))
        s = df[col].dropna().astype(float)
        if s.empty:
            st.warning("Is column mein koi value nahi hai.")
        else:
            lower, upper = outlier_bounds(s)
            n_out = int(((s < lower) | (s > upper)).sum())
            stats = {"Mean": s.mean(), "Median": s.median(), "Std Dev": s.std(), "Min": s.min(),
                     "Max": s.max(), "Skewness": s.skew(), "Kurtosis": s.kurtosis(), "Outliers": n_out}
            boxes = st.columns(4)
            for i, (name, value) in enumerate(stats.items()):
                boxes[i % 4].metric(name, f"{value:,}" if name == "Outliers" else f"{value:,.2f}")
            mode = s.mode()
            st.caption(f"Mode: {mode.iloc[0]:,.2f} | Q1: {s.quantile(.25):,.2f} | Q3: {s.quantile(.75):,.2f} | "
                       f"Outlier limit: {lower:,.2f} se {upper:,.2f}")
            plot(px.histogram(sample(df), x=col, marginal="box", title=f"{col} ka distribution"))

    if cats:
        st.subheader("📝 Categorical Columns")
        col = st.selectbox("Column chunein", cats, key=key("an_cat"))
        counts = df[col].astype(str).where(df[col].notna()).value_counts()
        if counts.empty:
            st.warning("Is column mein koi value nahi hai.")
        else:
            left, right = st.columns([2, 3])
            with left:
                show(counts.rename("Count").to_frame(), height=380)
            with right:
                top = counts.head(10)
                if len(counts) > 10:
                    top = pd.concat([top, pd.Series({"Others (baaki sab)": counts.iloc[10:].sum()})])
                plot(px.pie(values=top.to_numpy(), names=top.index.tolist(), hole=0.5, title=f"{col} ka distribution"))

    if len(nums) > 1:
        st.subheader("🔗 Correlation")
        method = st.radio("Method", ["pearson", "spearman"], horizontal=True, key="corr_method")
        use = nums[:40]
        corr = df[use].corr(method=method)
        plot(px.imshow(corr, text_auto=".2f" if len(use) <= 15 else False, aspect="auto",
                       color_continuous_scale="RdBu_r", zmin=-1, zmax=1, title="Correlation Heatmap"), 520)
        pairs = [(a, b, corr.loc[a, b]) for i, a in enumerate(use) for b in use[i + 1:] if pd.notna(corr.loc[a, b])]
        pairs.sort(key=lambda p: abs(p[2]), reverse=True)
        st.markdown("**Top 10 correlated pairs**")
        show(pd.DataFrame(pairs[:10], columns=["Feature 1", "Feature 2", "Correlation"]), hide_index=True)


# ───────────────────────────── Tab: Visualization ─────────────────────────────
def tab_visuals(df):
    nums, cats = num_columns(df), cat_columns(df)
    options = []
    if nums:
        options += ["Histogram", "Box Plot", "Violin Plot", "Line Chart"]
    if len(nums) >= 2:
        options.append("Scatter Plot")
    if len(nums) >= 3:
        options.append("3D Scatter")
    if cats:
        options += ["Bar Chart", "Treemap"]
    if not options:
        st.info("Chart ke liye kam se kam ek number ya category column chahiye.")
        return

    kind = st.selectbox("Chart type", options, key=key("viz_kind"))
    data = sample(df).copy()
    if len(df) > MAX_PLOT_ROWS:
        st.caption(f"Speed ke liye {MAX_PLOT_ROWS:,} rows ka sample dikhaya ja raha hai.")

    # Sirf kam categories wale columns color/group ke liye
    groups = ["None"] + [c for c in cats if df[c].nunique() <= 20]
    for c in cats:
        data[c] = data[c].astype(str).where(data[c].notna(), "(Khali)")

    def pick_group(label="Color / Group (optional)"):
        g = st.selectbox(label, groups, key=key("viz_group"))
        return None if g == "None" else g

    if kind in ("Histogram", "Box Plot", "Violin Plot"):
        left, right = st.columns(2)
        with left:
            col = st.selectbox("Column chunein", nums, key=key("viz_col"))
        with right:
            group = pick_group()
        if kind == "Histogram":
            bins = st.slider("Bins", 5, 100, 30, key="viz_bins")
            fig = px.histogram(data, x=col, color=group, nbins=bins, barmode="overlay", opacity=0.8)
        elif kind == "Box Plot":
            fig = px.box(data, y=col, x=group, color=group, points="outliers")
        else:
            fig = px.violin(data, y=col, x=group, color=group, box=True)
    elif kind == "Line Chart":
        picked = st.multiselect("Column chunein", nums, default=nums[:1], key=key("viz_lines"))
        if not picked:
            st.info("Kam se kam ek column chunein.")
            return
        ordered = data.sort_index()
        fig = go.Figure([go.Scatter(x=ordered.index, y=ordered[c], mode="lines", name=c) for c in picked])
        fig.update_layout(colorway=PALETTE, showlegend=True)
    elif kind in ("Scatter Plot", "3D Scatter"):
        axes = 3 if kind == "3D Scatter" else 2
        boxes = st.columns(axes + 1)
        picked = [boxes[i].selectbox("XYZ"[i] + "-Axis", nums, index=i, key=key(f"viz_axis{i}")) for i in range(axes)]
        with boxes[axes]:
            group = pick_group("Color (optional)")
        if axes == 2:
            fig = px.scatter(data, x=picked[0], y=picked[1], color=group, opacity=0.75)
        else:
            fig = px.scatter_3d(data, x=picked[0], y=picked[1], z=picked[2], color=group, opacity=0.75)
    else:
        col = st.selectbox("Column chunein", cats, key=key("viz_cat"))
        counts = df[col].astype(str).where(df[col].notna(), "(Khali)").value_counts().head(30)
        if kind == "Bar Chart":
            fig = go.Figure(go.Bar(x=counts.index.tolist(), y=counts.to_numpy(), marker_color=PALETTE[0]))
            fig.update_layout(xaxis_title=col, yaxis_title="Count", xaxis_type="category")
        else:
            fig = px.treemap(names=counts.index.tolist(), parents=[""] * len(counts), values=counts.to_numpy())

    fig.update_layout(title=kind)
    plot(fig, 560)


# ───────────────────────────── Tab: Cleaning ─────────────────────────────
def fill_missing(df, columns, method):
    out = df.copy()
    for c in columns:
        s = out[c]
        if method in ("Mean", "Median"):
            s = s.astype(float)
            value = s.mean() if method == "Mean" else s.median()
        else:
            mode = s.mode()
            value = mode.iloc[0] if len(mode) else np.nan
        if pd.notna(value):
            out[c] = s.fillna(value)
    return out


def tab_cleaning(df):
    nums, cats = num_columns(df), cat_columns(df)
    ss = st.session_state
    st.caption("Changes poore data par apply hote hain (sidebar filter se alag) aur Undo kiye ja sakte hain.")

    a, b, _ = st.columns([1, 1, 4])
    if a.button("↩️ Undo", disabled=not ss.history, width="stretch"):
        ss.df = ss.history[-1][1]
        ss.history = ss.history[:-1]
        ss.ver += 1
        st.rerun()
    if b.button("♻️ Reset", width="stretch"):
        ss.df, ss.history = ss.raw.copy(), []
        ss.ver += 1
        st.rerun()
    if ss.history:
        with st.expander("🧾 Kiye gaye changes"):
            st.markdown("\n".join(f"{i}. {label}" for i, (label, _) in enumerate(ss.history, 1)))

    left, right = st.columns(2)

    with left, st.container(border=True):
        st.markdown("#### ❌ Missing Values")
        missing = df.isna().sum()
        missing = missing[missing > 0]
        if missing.empty:
            st.success("Koi missing value nahi hai.")
        else:
            show(pd.DataFrame({"Missing": missing, "%": (missing / len(df) * 100).round(2)}))
            methods = ["Mode", "Rows drop karein"]
            if any(c in nums for c in missing.index):  # Mean/Median sirf numbers ke liye
                methods = ["Mean", "Median"] + methods
            method = st.selectbox("Tarika", methods, key=key("miss_method"))
            allowed = [c for c in missing.index if method not in ("Mean", "Median") or c in nums]
            picked = st.multiselect("Column", allowed, default=allowed, key=key(f"miss_cols_{method}"))
            if st.button("Apply karein", key="btn_missing", type="primary", disabled=not picked):
                new = df.dropna(subset=picked) if method == "Rows drop karein" else fill_missing(df, picked, method)
                apply_change(f"Missing values: {method} ({len(picked)} columns)", new)

    with right, st.container(border=True):
        st.markdown("#### 🧽 Duplicates aur Columns")
        dup = int(df.duplicated().sum())
        st.write(f"Duplicate rows: **{dup}**")
        if st.button("Duplicates hatayein", disabled=not dup):
            apply_change(f"{dup} duplicates hataye", df.drop_duplicates())
        drop = st.multiselect("Hatane wale columns", df.columns.tolist(), key=key("drop_cols"))
        if st.button("Columns hatayein", disabled=not drop):
            apply_change(f"Columns hataye: {', '.join(drop)}", df.drop(columns=drop))

    with left, st.container(border=True):
        st.markdown("#### 🎯 Outliers (IQR)")
        if nums:
            col = st.selectbox("Column", nums, key=key("out_col"))
            lower, upper = outlier_bounds(df[col].astype(float))
            is_out = (df[col] < lower) | (df[col] > upper)
            count = int(is_out.sum())
            st.write(f"Outliers: **{count}**")
            if count > len(df) * 0.2:
                st.warning("20% se zyada rows outlier dikh rahi hain, hatane se pehle check kar lein.")
            action = st.radio("Kya karein?", ["Rows hatayein", "Limit tak clip karein"], horizontal=True, key=key("out_act"))
            if st.button("Outliers theek karein", disabled=not count):
                if action == "Rows hatayein":
                    new = df[~is_out]
                else:
                    new = df.copy()
                    new[col] = new[col].astype(float).clip(lower, upper)
                apply_change(f"{col}: {count} outliers ({action})", new)
        else:
            st.info("Koi number column nahi hai.")

    with right, st.container(border=True):
        st.markdown("#### 🔄 Data type badlein")
        col = st.selectbox("Column", df.columns.tolist(), key=key("type_col"))
        target = st.selectbox("Naya type", ["Number", "Date", "Text"], key=key("type_to"))
        if st.button("Type badlein"):
            s = df[col]
            if target == "Number":
                new_s = pd.to_numeric(s.astype(str).str.replace(",", "").str.strip(), errors="coerce")
            elif target == "Date":
                new_s = pd.to_datetime(s.astype(str), errors="coerce", format="mixed", utc=True).dt.tz_localize(None)
            else:
                new_s = s.astype(str).where(s.notna())
            if s.notna().any() and new_s.notna().sum() == 0:
                st.error("Koi bhi value is type mein convert nahi ho saki.")
            else:
                lost = int(s.notna().sum() - new_s.notna().sum())
                new = df.copy()
                new[col] = new_s
                apply_change(f"{col} → {target}" + (f" ({lost} values khali hui)" if lost else ""), new)

    with left, st.container(border=True):
        st.markdown("#### 🔢 Encoding")
        if cats:
            kind = st.selectbox("Type", ["One-Hot", "Label Encoding"], key=key("enc_kind"))
            limit_ok = [c for c in cats if kind == "Label Encoding" or df[c].nunique() <= 50]
            picked = st.multiselect("Column", limit_ok, key=key(f"enc_cols_{kind}"))
            if kind == "One-Hot" and len(limit_ok) < len(cats):
                st.caption("50 se zyada categories wale columns One-Hot ke liye hide kiye gaye hain.")
            if st.button("Encode karein", disabled=not picked):
                if kind == "One-Hot":
                    new = pd.get_dummies(df, columns=picked, dtype=int)
                    new = tidy_frame(new)
                else:
                    new = df.copy()
                    for c in picked:
                        codes, _ = pd.factorize(new[c].astype(str).where(new[c].notna()), sort=True)
                        new[c] = pd.Series(codes, index=new.index).where(codes >= 0)
                apply_change(f"{kind}: {', '.join(picked)}", new)
        else:
            st.info("Koi categorical column nahi hai.")

    with right, st.container(border=True):
        st.markdown("#### ⚖️ Scaling")
        if nums:
            kind = st.selectbox("Scaler", ["Standard", "MinMax"], key=key("scale_kind"))
            picked = st.multiselect("Column", nums, key=key("scale_cols"))
            usable = [c for c in picked if df[c].notna().any()]
            if st.button("Scale karein", disabled=not usable):
                scaler = StandardScaler() if kind == "Standard" else MinMaxScaler()
                new = df.copy()
                scaled = scaler.fit_transform(new[usable].astype(float))
                for i, c in enumerate(usable):
                    new[c] = scaled[:, i]
                apply_change(f"{kind} scaling: {', '.join(usable)}", new)
        else:
            st.info("Koi number column nahi hai.")


# ───────────────────────────── Tab: Machine Learning ─────────────────────────────
def model_ready(X, numeric):
    """sklearn ke liye clean types: number → float, baaki → text"""
    X = X.copy()
    for c in X.columns:
        if c in numeric:
            X[c] = pd.to_numeric(X[c], errors="coerce").astype(float)
        else:
            X[c] = X[c].astype(object).map(lambda v: np.nan if pd.isna(v) else str(v))
    return X


def train_models(df, target, features, task, test_size):
    data = df.dropna(subset=[target])
    data = sample(data, MAX_TRAIN_ROWS)
    numeric = [c for c in features if c in num_columns(df) and data[c].notna().any()]
    categorical = [c for c in features if c in cat_columns(df) and data[c].notna().any()]
    features = numeric + categorical
    if not features:
        raise ValueError("Chune gaye feature columns khali hain.")
    X = model_ready(data[features], numeric)
    notes = []

    if task == "classification":
        y = data[target].astype(str)
        counts = y.value_counts()
        rare = counts[counts < 2].index
        if len(rare):
            keep = ~y.isin(rare)
            X, y = X[keep], y[keep]
            notes.append(f"{len(rare)} aisi classes hata di gayi jinmein sirf 1 row thi.")
        n_classes = y.nunique()
        if n_classes < 2:
            raise ValueError("Classification ke liye kam se kam 2 classes (har ek mein 2+ rows) chahiye.")
        if n_classes > 50:
            raise ValueError(f"Target mein {n_classes} classes hain. Regression chunein ya koi doosra target lein.")
        n_test = max(int(np.ceil(len(y) * test_size)), n_classes)
        if len(y) - n_test < n_classes:
            raise ValueError("Training ke liye rows bahut kam hain.")
        X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=n_test, stratify=y, random_state=42)
        folds = min(5, int(y_tr.value_counts().min()))
        cv = StratifiedKFold(folds, shuffle=True, random_state=42) if folds >= 2 else None
        scoring = "f1_weighted"
        models = {"Logistic Regression": LogisticRegression(max_iter=2000),
                  "Random Forest": RandomForestClassifier(n_estimators=150, random_state=42),
                  "Gradient Boosting": GradientBoostingClassifier(random_state=42)}
        if n_classes > 10:  # zyada classes par ye bahut slow hota hai
            del models["Gradient Boosting"]
    else:
        y = data[target].astype(float)
        if len(y) < 10:
            raise ValueError("Regression ke liye kam se kam 10 rows chahiye.")
        X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=test_size, random_state=42)
        cv = KFold(min(5, len(y_tr) // 2), shuffle=True, random_state=42)
        scoring = "r2"
        models = {"Ridge Regression": Ridge(),
                  "Random Forest": RandomForestRegressor(n_estimators=150, random_state=42),
                  "Gradient Boosting": GradientBoostingRegressor(random_state=42)}

    parts = []
    if numeric:
        parts.append(("num", Pipeline([("fill", SimpleImputer(strategy="median")),
                                       ("scale", StandardScaler())]), numeric))
    if categorical:
        parts.append(("cat", Pipeline([("fill", SimpleImputer(strategy="most_frequent")),
                                       ("onehot", OneHotEncoder(handle_unknown="ignore", max_categories=30,
                                                                sparse_output=False))]), categorical))

    rows, fitted = [], {}
    for name, model in models.items():
        pipe = Pipeline([("prep", ColumnTransformer(parts)), ("model", model)])
        score = np.nan
        if cv is not None:
            score = cross_val_score(pipe, X_tr, y_tr, cv=cv, scoring=scoring, error_score=np.nan).mean()
        pipe.fit(X_tr, y_tr)  # cross_val_score sirf copy par chalta hai
        pred = pipe.predict(X_te)
        if task == "classification":
            row = {"Model": name, "CV F1": score, "Test Accuracy": accuracy_score(y_te, pred),
                   "Test F1": f1_score(y_te, pred, average="weighted", zero_division=0)}
        else:
            row = {"Model": name, "CV R²": score, "Test R²": r2_score(y_te, pred),
                   "MAE": mean_absolute_error(y_te, pred), "RMSE": np.sqrt(mean_squared_error(y_te, pred))}
        rows.append(row)
        fitted[name] = pipe

    board = pd.DataFrame(rows)
    # Best model CV se chuno, test data se nahi
    rank = board.iloc[:, 1]
    best = board.loc[rank.idxmax(), "Model"] if rank.notna().any() else "Random Forest"
    pipe = fitted[best]
    imp = permutation_importance(pipe, sample(X_te, 1000), y_te.loc[sample(X_te, 1000).index],
                                 n_repeats=5, random_state=42, scoring=scoring if len(y_te) > 1 else None)
    importance = pd.DataFrame({"Feature": features, "Importance": imp.importances_mean}
                              ).sort_values("Importance", ascending=False)

    pred = pipe.predict(X_te)
    defaults = {}
    for c in features:
        s = X[c].dropna()
        defaults[c] = float(s.median()) if c in numeric else s.value_counts().index.tolist()[:200]

    return {"task": task, "target": target, "features": features, "numeric": numeric, "board": board,
            "best": best, "pipe": pipe, "importance": importance, "y_test": y_te.to_numpy(), "pred": pred,
            "defaults": defaults, "notes": notes, "rows": len(y)}


def looks_like_id(s):
    return s.nunique() > 50 and s.nunique() > 0.9 * s.notna().sum()


def section_supervised(df):
    st.markdown("#### 🎯 AutoML: Models ka comparison")
    candidates = num_columns(df) + cat_columns(df)
    if len(candidates) < 2:
        st.info("Model ke liye kam se kam 2 columns chahiye.")
        return
    last = df.columns[-1]
    target = st.selectbox("Target column", candidates,
                          index=candidates.index(last) if last in candidates else 0, key=key("ml_target"))

    s = df[target].dropna()
    is_number = target in num_columns(df)
    looks_class = not is_number or (s.nunique() <= 10 and bool((s % 1 == 0).all()))
    if is_number:
        names = {"classification": "Classification", "regression": "Regression"}
        task = st.radio("Problem type", list(names), index=0 if looks_class else 1, format_func=names.get,
                        horizontal=True, key=key(f"ml_task_{target}"))
    else:
        task = "classification"
        st.caption("Text target → Classification")

    others = [c for c in candidates if c != target]
    default = [c for c in others if not (c in cat_columns(df) and looks_like_id(df[c]))]
    features = st.multiselect("Feature columns", others, default=default, key=key(f"ml_feat_{target}"))
    test_size = st.slider("Test data ka hissa", 0.1, 0.4, 0.2, 0.05, key="ml_test")

    signature = (st.session_state.ver, len(df), int(df.index.to_numpy().sum()), target, task,
                 tuple(features), test_size)
    if st.button("🚀 Model train karein", type="primary", disabled=not features):
        try:
            with st.spinner("Models train ho rahe hain…"):
                st.session_state.ml = {"sig": signature, **train_models(df, target, features, task, test_size)}
        except ValueError as e:
            st.session_state.ml = None
            st.error(str(e))

    res = st.session_state.ml
    if not res:
        return
    if res["sig"] != signature:
        st.info("Settings ya data badal gaya hai, dobara train karein.")
        return

    st.success(f"🏆 Best model: **{res['best']}** ({res['rows']:,} rows par)")
    for note in res["notes"]:
        st.warning(note)
    cv_score = res["board"].iloc[:, 1].max()
    if res["task"] == "regression" and cv_score <= 0:
        st.warning("Koi bhi model average se behtar predict nahi kar paya. Shayad ye features target ko explain nahi karte.")
    show(res["board"].round(4), hide_index=True)
    st.caption("Scores: F1/Accuracy/R² jitna 1 ke paas utna accha; MAE/RMSE jitna kam utna accha.")

    left, right = st.columns(2)
    with left:
        top = res["importance"].head(12).iloc[::-1]
        plot(px.bar(top, x="Importance", y="Feature", orientation="h", title="Permutation Feature Importance"))
    with right:
        if res["task"] == "classification":
            labels = sorted(set(res["y_test"]) | set(res["pred"]))
            matrix = confusion_matrix(res["y_test"], res["pred"], labels=labels)
            fig = px.imshow(matrix, x=labels, y=labels, text_auto=True, color_continuous_scale="Purples",
                            labels={"x": "Predicted", "y": "Actual"}, title="Confusion Matrix")
            fig.update_xaxes(type="category")
            fig.update_yaxes(type="category")
        else:
            fig = px.scatter(x=res["y_test"], y=res["pred"], title="Actual vs Predicted",
                             labels={"x": "Actual", "y": "Predicted"})
            lo = float(min(res["y_test"].min(), res["pred"].min()))
            hi = float(max(res["y_test"].max(), res["pred"].max()))
            fig.add_shape(type="line", x0=lo, y0=lo, x1=hi, y1=hi, line=dict(dash="dash", color=PALETTE[1]))
        plot(fig)

    st.markdown("#### 🔮 Naya prediction karein")
    with st.form("predict_form"):
        boxes = st.columns(3)
        values = {}
        for i, f in enumerate(res["features"]):
            box, default_value = boxes[i % 3], res["defaults"][f]
            if f in res["numeric"]:
                values[f] = box.number_input(f, value=default_value, key=key(f"pred_{f}"))
            else:
                values[f] = box.selectbox(f, default_value, key=key(f"pred_{f}"))
        submitted = st.form_submit_button("Predict karein")
    if submitted:
        row = model_ready(pd.DataFrame([values]), res["numeric"])
        out = res["pipe"].predict(row)[0]
        text = f"{out:,.3f}" if res["task"] == "regression" else str(out)
        st.success(f"**{res['target']}** ka prediction: **{text}**")
        if res["task"] == "classification":
            proba = res["pipe"].predict_proba(row)[0]
            show(pd.DataFrame({"Class": res["pipe"].classes_, "Probability": proba.round(3)}), hide_index=True)

    st.download_button("📦 Model download karein (.pkl)", pickle.dumps(res["pipe"]), "model.pkl")


def numeric_matrix(df):
    """Clustering/PCA ke liye: khali values bharo aur scale karo"""
    cols = [c for c in num_columns(df) if df[c].nunique() > 1]
    if len(cols) < 2 or len(df) < 3:
        return cols, None
    values = SimpleImputer(strategy="median").fit_transform(df[cols].astype(float))
    return cols, StandardScaler().fit_transform(values)


def section_clusters(df):
    st.markdown("#### 🧩 K-Means Clustering")
    data = sample(df, MAX_TRAIN_ROWS)
    cols, X = numeric_matrix(data)
    distinct = 0 if X is None else len(np.unique(X, axis=0))
    if distinct < 3:
        st.info("Clustering ke liye 2+ varying number columns aur 3+ alag rows chahiye.")
        return
    max_k = min(10, distinct - 1)
    k = st.slider("Clusters (K)", 2, max_k, min(3, max_k), key=key("km_k")) if max_k > 2 else 2
    signature = (st.session_state.ver, len(df), int(df.index.to_numpy().sum()), k)
    if st.button("Clusters banayein"):
        labels = KMeans(n_clusters=k, n_init=10, random_state=42).fit_predict(X)
        score = silhouette_score(X, labels, sample_size=min(3000, len(X)), random_state=42)
        st.session_state.clusters = (signature, labels, score)
    saved = st.session_state.clusters
    if saved and saved[0] == signature:
        _, labels, score = saved
        st.metric("Silhouette Score (-1 se 1, zyada behtar)", f"{score:.3f}")
        xy = PCA(n_components=2, random_state=42).fit_transform(X)
        plot(px.scatter(x=xy[:, 0], y=xy[:, 1], color=(labels + 1).astype(str),
                        labels={"x": "PC1", "y": "PC2", "color": "Cluster"}, title="Clusters (PCA par)"), 500)
        profile = data[cols].groupby(labels + 1).mean().round(2)
        profile.index.name = "Cluster"
        st.markdown("**Har cluster ka average**")
        show(profile)


def section_pca(df):
    st.markdown("#### 🔄 PCA (dimensions kam karna)")
    cols, X = numeric_matrix(sample(df, MAX_TRAIN_ROWS))
    if X is None:
        st.info("PCA ke liye kam se kam 2 varying number columns chahiye.")
        return
    limit = min(10, len(cols), len(X))
    n = st.slider("Components", 2, limit, 2, key=key("pca_n")) if limit > 2 else 2
    pca = PCA(n_components=n, random_state=42)
    comp = pca.fit_transform(X)
    left, right = st.columns(2)
    with left:
        plot(px.scatter(x=comp[:, 0], y=comp[:, 1], labels={"x": "PC1", "y": "PC2"}, title="PCA Projection"))
    with right:
        ratio = pca.explained_variance_ratio_
        plot(px.bar(x=[f"PC{i + 1}" for i in range(n)], y=ratio, labels={"x": "PC", "y": "Variance"},
                    title="Explained Variance"))
    st.write(f"**Total variance:** {ratio.sum():.2%}")
    st.markdown("**Loadings**")
    show(pd.DataFrame(pca.components_.T, index=cols, columns=[f"PC{i + 1}" for i in range(n)]).round(3))


def tab_ml(df):
    mode = st.radio("Module", ["Prediction (AutoML)", "Clustering", "PCA"], horizontal=True, key="ml_mode")
    {"Prediction (AutoML)": section_supervised, "Clustering": section_clusters, "PCA": section_pca}[mode](df)


# ───────────────────────────── Tab: Export ─────────────────────────────
@st.cache_data
def to_csv_bytes(df):
    return df.to_csv(index=False).encode("utf-8-sig")  # Excel mein Unicode text sahi dikhe


@st.cache_data
def to_excel_bytes(df):
    bad = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f]")
    clean = df.copy()
    for c in cat_columns(clean):
        clean[c] = clean[c].astype(object).map(lambda v: bad.sub("", v) if isinstance(v, str) else v)
    for c in clean.select_dtypes(include=["datetimetz"]).columns:
        clean[c] = clean[c].dt.tz_localize(None)
    clean.columns = [bad.sub("", c) for c in clean.columns]
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as writer:
        clean.to_excel(writer, index=False, sheet_name="data")
    return buf.getvalue()


def markdown_table(df):
    def cell(v):
        return str(v).replace("|", "\\|").replace("\n", " ")

    lines = ["| " + " | ".join(map(cell, df.columns)) + " |", "|" + "---|" * df.shape[1]]
    lines += ["| " + " | ".join(map(cell, row)) + " |" for row in df.itertuples(index=False)]
    return "\n".join(lines)


def build_report(df):
    stats = df.describe(include="all").transpose().astype(object)
    stats = stats.where(stats.notna(), "").reset_index().rename(columns={"index": "Column"})
    history = [label for label, _ in st.session_state.history] or ["Koi change nahi"]
    return "\n\n".join([
        "# Data Analysis Report",
        "## Summary",
        "\n".join([f"- Total rows: {len(df)}", f"- Total columns: {df.shape[1]}",
                   f"- Numerical columns: {len(num_columns(df))}", f"- Categorical columns: {len(cat_columns(df))}",
                   f"- Missing values: {int(df.isna().sum().sum())}",
                   f"- Duplicate rows: {int(df.duplicated().sum())}"]),
        "## Column details", markdown_table(column_info(df)),
        "## Statistics", markdown_table(stats),
        "## Insights", "\n".join(f"- {n}" for n in insights(df)) or "Koi nahi",
        "## Cleaning steps", "\n".join(f"- {h}" for h in history),
    ])


def tab_export(full, view):
    data = full
    if len(view) < len(full):
        if st.radio("Kaunsa data?", ["Poora", "Filtered"], horizontal=True, key="exp_scope") != "Poora":
            data = view
    st.write(f"Size: **{data.shape[0]:,} × {data.shape[1]}**")
    a, b, c = st.columns(3)
    a.download_button("📄 CSV", to_csv_bytes(data), "processed_data.csv", "text/csv", width="stretch")
    if len(data) < 1_048_576 and data.shape[1] <= 16_384:
        b.download_button("📗 Excel", to_excel_bytes(data), "processed_data.xlsx",
                          "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet", width="stretch")
    else:
        b.info("Data Excel ki limit se bada hai, CSV lein.")
    report = build_report(data)
    c.download_button("📝 Report (.md)", report, "analysis_report.md", "text/markdown", width="stretch")
    with st.expander("Report preview"):
        st.markdown(report)


# ───────────────────────────── Main app ─────────────────────────────
def landing():
    cards = [("📊 Analysis", "Quality score, smart insights, correlation, outliers"),
             ("📈 Visualization", "9 interactive charts, 3D plot, dynamic filters"),
             ("🤖 Machine Learning", "AutoML comparison, naya prediction, clustering, PCA")]
    for box, (title, text) in zip(st.columns(3), cards):
        box.markdown(f'<div class="card"><h4>{html.escape(title)}</h4>{html.escape(text)}</div>',
                     unsafe_allow_html=True)
    st.write("")
    st.info("👈 Sidebar se CSV/Excel upload karein, ya demo data try karein.")


def safely(render, *args):
    """Ek tab mein problem aaye to baaki app chalti rahe"""
    try:
        render(*args)
    except Exception as e:
        st.error(f"Is section mein error: {e}")
        with st.expander("Technical details"):
            st.exception(e)


def main():
    st.markdown(CSS, unsafe_allow_html=True)
    st.markdown('<div class="hero"><h1>🚀 Advanced Data Studio</h1>'
                "<p>Analysis · Visualization · Cleaning · Machine Learning</p></div>", unsafe_allow_html=True)

    st.sidebar.header("⚙️ Settings")
    uploaded = st.sidebar.file_uploader("CSV / Excel file chunein", type=["csv", "xlsx"])
    if st.sidebar.button("🧪 Demo data try karein", width="stretch"):
        st.session_state.demo = True

    try:
        if uploaded is not None:
            signature = ("file", uploaded.name, getattr(uploaded, "file_id", uploaded.size))
            if st.session_state.get("sig") != signature:
                df = load_file(uploaded.getvalue(), uploaded.name)
                if df.empty:
                    st.warning("File mein koi data row nahi hai.")
                    return
                init_dataset(df, signature)
            st.session_state.demo = False
        elif st.session_state.get("demo"):
            if st.session_state.get("sig") != ("demo",):
                init_dataset(demo_data(), ("demo",))
        else:
            st.session_state.sig = None
            landing()
            return
    except Exception as e:
        st.error(f"❌ File read nahi ho saki: {e}")
        return

    if "flash" in st.session_state:
        st.toast(f"✅ {st.session_state.pop('flash')}")

    full = st.session_state.df
    st.sidebar.caption(f"Memory: {full.memory_usage(deep=True).sum() / 1024**2:.2f} MB")
    try:
        view = sidebar_filters(full)
    except Exception as e:
        st.sidebar.error(f"Filter error: {e}")
        view = full

    tabs = st.tabs(["📊 Overview", "🔍 Analysis", "📈 Visualization", "🧹 Cleaning", "🤖 Machine Learning", "💾 Export"])
    pages = [(tab_overview, view), (tab_analysis, view), (tab_visuals, view),
             (tab_cleaning, full), (tab_ml, view)]
    for tab, (render, data) in zip(tabs, pages):
        with tab:
            safely(render, data)
    with tabs[5]:
        safely(tab_export, full, view)


if __name__ == "__main__":
    main()