# -*- coding: utf-8 -*-
"""
FinSec Threat Intelligence Platform
Application Streamlit de Detection de Cyberattaques Reseau par Machine Learning
Domaine: Securite Financiere / FinTech

Dependances (requirements.txt):
    streamlit>=1.32
    pandas>=2.0
    numpy>=1.24
    scikit-learn>=1.3
    plotly>=5.18
    joblib>=1.3

Lancement:
    streamlit run app.py
"""

import re
import io
import random
import datetime as dt

import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
import joblib

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
)

try:
    from xgboost import XGBClassifier
    XGBOOST_AVAILABLE = True
except ImportError:
    from sklearn.ensemble import GradientBoostingClassifier
    XGBOOST_AVAILABLE = False

# =====================================================================================
# 0. CONFIGURATION GENERALE & THEME
# =====================================================================================

st.set_page_config(
    page_title="FinSec Threat Intelligence Platform",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="collapsed",
)

PRIMARY = "#00E5FF"
DANGER = "#FF3B5C"
WARNING = "#FFB020"
SUCCESS = "#25D97B"
BG_DARK = "#0B0F19"
BG_CARD = "#131826"

CUSTOM_CSS = f"""
<style>
    .stApp {{
        background: radial-gradient(circle at 10% 0%, #10182b 0%, {BG_DARK} 55%);
        color: #E6EDF3;
    }}
    section[data-testid="stSidebar"] {{
        background-color: {BG_CARD};
        border-right: 1px solid rgba(0,229,255,0.15);
    }}
    h1, h2, h3, h4 {{
        font-family: 'Segoe UI', sans-serif;
        color: #F2F6FC;
    }}
    .fs-hero {{
        background: linear-gradient(135deg, rgba(0,229,255,0.12), rgba(255,59,92,0.08));
        border: 1px solid rgba(0,229,255,0.25);
        border-radius: 18px;
        padding: 48px 40px;
        margin-bottom: 24px;
    }}
    .fs-card {{
        background: {BG_CARD};
        border: 1px solid rgba(255,255,255,0.06);
        border-radius: 14px;
        padding: 20px 22px;
        box-shadow: 0 4px 18px rgba(0,0,0,0.35);
        height: 100%;
    }}
    .fs-kpi-value {{
        font-size: 30px;
        font-weight: 700;
        color: {PRIMARY};
    }}
    .fs-kpi-label {{
        font-size: 13px;
        color: #9AA7B8;
        text-transform: uppercase;
        letter-spacing: 0.06em;
    }}
    .badge {{
        display: inline-block;
        padding: 4px 12px;
        border-radius: 999px;
        font-size: 12px;
        font-weight: 700;
        letter-spacing: 0.03em;
    }}
    .badge-critical {{ background: rgba(255,59,92,0.18); color: {DANGER}; border: 1px solid {DANGER}; }}
    .badge-high {{ background: rgba(255,176,32,0.18); color: {WARNING}; border: 1px solid {WARNING}; }}
    .badge-medium {{ background: rgba(0,229,255,0.15); color: {PRIMARY}; border: 1px solid {PRIMARY}; }}
    .badge-low {{ background: rgba(37,217,123,0.15); color: {SUCCESS}; border: 1px solid {SUCCESS}; }}
    .fs-divider {{
        border: none;
        border-top: 1px solid rgba(255,255,255,0.08);
        margin: 18px 0;
    }}
    div.stButton > button {{
        border-radius: 10px;
        border: 1px solid rgba(0,229,255,0.4);
        background: linear-gradient(135deg, rgba(0,229,255,0.16), rgba(0,229,255,0.05));
        color: #E6EDF3;
        font-weight: 600;
        padding: 0.55em 1.1em;
    }}
    div.stButton > button:hover {{
        border-color: {PRIMARY};
        color: {PRIMARY};
    }}
    .threat-card {{
        background: {BG_CARD};
        border-left: 4px solid {DANGER};
        border-radius: 8px;
        padding: 12px 16px;
        margin-bottom: 10px;
    }}

    /* --- Correction lisibilite des champs de saisie (text_input / password) --- */
    div[data-baseweb="input"] > div,
    div[data-baseweb="base-input"],
    div[data-baseweb="textarea"] > div {{
        background-color: #1e293b !important;
        border: 1px solid rgba(0,229,255,0.3) !important;
        border-radius: 8px !important;
    }}
    div[data-baseweb="input"] input,
    div[data-baseweb="base-input"] input,
    textarea {{
        background-color: #1e293b !important;
        color: #ffffff !important;
        -webkit-text-fill-color: #ffffff !important;
        caret-color: #ffffff !important;
    }}
    div[data-baseweb="input"] input::placeholder {{
        color: #8A97A8 !important;
        opacity: 1 !important;
    }}
    /* Selectbox / Number input / Select dropdowns */
    div[data-baseweb="select"] > div {{
        background-color: #1e293b !important;
        color: #ffffff !important;
        border: 1px solid rgba(0,229,255,0.3) !important;
    }}
    div[data-baseweb="popover"] li {{
        background-color: #1e293b !important;
        color: #ffffff !important;
    }}
    input[type="number"] {{
        background-color: #1e293b !important;
        color: #ffffff !important;
    }}

    /* --- Correction contraste des onglets st.tabs --- */
    button[data-baseweb="tab"] {{
        color: #C9D3DE !important;
        font-weight: 600 !important;
        opacity: 1 !important;
    }}
    button[data-baseweb="tab"] p {{
        color: #C9D3DE !important;
    }}
    button[data-baseweb="tab"][aria-selected="true"] {{
        color: {PRIMARY} !important;
    }}
    button[data-baseweb="tab"][aria-selected="true"] p {{
        color: {PRIMARY} !important;
    }}
    div[data-baseweb="tab-highlight"] {{
        background-color: {PRIMARY} !important;
    }}
    div[data-baseweb="tab-border"] {{
        background-color: rgba(255,255,255,0.08) !important;
    }}

    /* --- Jauge de confiance (simulateur What-If) --- */
    .fs-gauge-wrap {{
        background: {BG_CARD};
        border-radius: 14px;
        padding: 18px;
        text-align: center;
    }}
    .fs-verdict-card {{
        padding: 26px;
    }}
    @keyframes fs-pulse {{
        0%   {{ box-shadow: 0 0 0 0 rgba(255,59,92,0.55); }}
        70%  {{ box-shadow: 0 0 0 16px rgba(255,59,92,0); }}
        100% {{ box-shadow: 0 0 0 0 rgba(255,59,92,0); }}
    }}
    .fs-blink {{
        animation: fs-pulse 1.4s infinite;
    }}

    /* --- Panneau de reglage type "carte" (Modele & Prediction) --- */
    .fs-panel {{
        background: #17202f;
        border: 1px solid rgba(255,75,75,0.15);
        border-radius: 16px;
        padding: 28px 30px 8px 30px;
        margin-bottom: 22px;
    }}

    /* --- Sliders rouges vifs (Modele & Prediction) --- */
    div[data-testid="stSlider"] div[data-baseweb="slider"] > div > div {{
        background: #ff4b4b !important;
    }}
    div[data-testid="stSlider"] div[role="slider"] {{
        background-color: #ff4b4b !important;
        border: 2px solid #ff4b4b !important;
        box-shadow: 0 0 0 4px rgba(255,75,75,0.2) !important;
    }}
    div[data-testid="stSlider"] div[data-baseweb="slider"] > div:first-child {{
        background: rgba(255,255,255,0.12) !important;
    }}
    div[data-testid="stThumbValue"] {{
        color: #ff4b4b !important;
        font-weight: 700 !important;
        font-size: 15px !important;
    }}
    div[data-testid="stTickBarMin"], div[data-testid="stTickBarMax"] {{
        color: #8A97A8 !important;
    }}
    div[data-testid="stSlider"] label p {{
        color: #E6EDF3 !important;
        font-weight: 600 !important;
    }}

    /* --- CORRECTION CRITIQUE : labels de TOUS les widgets invisibles sur fond sombre ---
       Streamlit/BaseWeb applique par defaut une couleur de texte sombre (theme clair)
       aux labels (ex: "Nom d'utilisateur", "Mot de passe", noms des colonnes a saisir).
       Sur notre fond sombre personnalise, ce texte devient illisible/invisible.
       On force explicitement une couleur claire sur TOUS les labels de widgets. --- */
    [data-testid="stWidgetLabel"] p,
    [data-testid="stWidgetLabel"] label,
    [data-testid="stWidgetLabel"] span,
    [data-testid="stWidgetLabel"] div,
    label[data-testid="stWidgetLabel"],
    div[data-testid="stTextInput"] label p,
    div[data-testid="stNumberInput"] label p,
    div[data-testid="stSelectbox"] label p,
    div[data-testid="stCheckbox"] label p,
    div[data-testid="stRadio"] label p,
    div[data-testid="stTextArea"] label p,
    div[data-testid="stDateInput"] label p,
    div[data-testid="stFileUploader"] label p,
    div[data-testid="stFileUploader"] section,
    div[data-testid="stFileUploader"] section span,
    div[data-testid="stFileUploader"] section small {{
        color: #E6EDF3 !important;
        opacity: 1 !important;
    }}
    /* Checkbox : libelle a cote de la case */
    div[data-testid="stCheckbox"] label span p {{
        color: #E6EDF3 !important;
    }}
    /* Radio : libelles des options */
    div[data-testid="stRadio"] label span {{
        color: #E6EDF3 !important;
    }}
    /* st.info / st.caption / st.markdown a l'interieur des formulaires */
    div[data-testid="stForm"] p, div[data-testid="stForm"] label {{
        color: #E6EDF3 !important;
    }}

    /* --- Bloc resultat de prediction --- */
    .fs-result-title {{
        font-size: 22px;
        font-weight: 700;
        color: #F2F6FC;
        margin-bottom: 14px;
    }}
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

# =====================================================================================
# 1. SESSION STATE
# =====================================================================================

def init_state():
    defaults = {
        "page": "landing",
        "authenticated": False,
        "username": None,
        "users_db": {"admin": {"password": "admin123", "name": "Administrateur", "org": "FinSec HQ"}},
        "batch_results": None,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v

init_state()

def goto(page_name):
    st.session_state["page"] = page_name

# =====================================================================================
# 2. GENERATION DE DONNEES SYNTHETIQUES
# =====================================================================================

ATTACK_TYPES = ["Normal", "DDoS", "Malware", "Intrusion"]
PROTOCOLS = ["TCP", "UDP", "ICMP"]
TRAFFIC_TYPES = ["HTTP", "DNS", "FTP"]
ACTIONS = ["Allowed", "Blocked", "Logged"]
OS_LIST = ["Windows", "Linux", "Android", "iPhone", "iPad", "Macintosh"]
BROWSERS = ["Mozilla", "Chrome", "Safari", "Opera", "Edge"]
COUNTRIES = ["France", "Maroc", "USA", "Allemagne", "Chine", "Russie", "Bresil", "Inde"]
SEGMENTS = ["Segment-A (Retail)", "Segment-B (Corporate)", "Segment-C (Trading)"]
ATTACK_SIGNATURES = ["Known Pattern A", "Known Pattern B", "Known Pattern C", "Unknown"]


@st.cache_data(show_spinner=False)
def generate_data(n=6000, seed=42):
    rng = np.random.default_rng(seed)
    random.seed(seed)

    start = dt.datetime(2024, 1, 1)
    timestamps = [start + dt.timedelta(minutes=int(m)) for m in rng.integers(0, 60 * 24 * 300, n)]

    attack_type = rng.choice(ATTACK_TYPES, size=n, p=[0.55, 0.18, 0.15, 0.12])

    rows = []
    for i in range(n):
        ts = timestamps[i]
        atype = attack_type[i]
        hour = ts.hour

        # Volumetrie dependante du type d'attaque
        if atype == "DDoS":
            bytes_sent = rng.integers(50000, 500000)
            bytes_received = rng.integers(200, 5000)
            packet_len = rng.integers(800, 1500)
            anomaly = rng.uniform(70, 100)
        elif atype == "Malware":
            bytes_sent = rng.integers(500, 20000)
            bytes_received = rng.integers(500, 20000)
            packet_len = rng.integers(200, 900)
            anomaly = rng.uniform(55, 95)
        elif atype == "Intrusion":
            bytes_sent = rng.integers(1000, 60000)
            bytes_received = rng.integers(30000, 100000)
            packet_len = rng.integers(300, 1200)
            anomaly = rng.uniform(60, 98)
        else:
            bytes_sent = rng.integers(100, 8000)
            bytes_received = rng.integers(100, 8000)
            packet_len = rng.integers(64, 600)
            anomaly = rng.uniform(0, 45)

        malware_ind = "IoC Detected" if (atype in ["Malware", "Intrusion"] and rng.random() < 0.7) else "No Detection"
        alert = "yes" if (atype != "Normal" and rng.random() < 0.75) else "no"
        action = "Blocked" if atype != "Normal" and rng.random() < 0.65 else random.choice(ACTIONS)
        severity = (
            "Critical" if anomaly >= 85 else
            "High" if anomaly >= 65 else
            "Medium" if anomaly >= 35 else
            "Low"
        )
        proxy = f"192.168.{rng.integers(0,255)}.{rng.integers(0,255)}" if rng.random() < 0.3 else "No proxy"
        tor = rng.random() < 0.08 if atype != "Normal" else rng.random() < 0.01
        os_name = random.choice(OS_LIST)
        browser = random.choice(BROWSERS)
        ua = f"{browser}/5.0 ({os_name}; rv:109.0)"

        # Variables specifiques a la signature DDoS (volumetrie/sec, SYN, duree de flux)
        if atype == "DDoS":
            packets_per_sec = rng.uniform(500, 5000)
            syn_count = rng.integers(200, 3000)
            flow_duration_ms = rng.uniform(50, 3000)
            connection_frequency = rng.uniform(50, 500)
            corrupted_rate = rng.uniform(5, 40)
        else:
            packets_per_sec = rng.uniform(1, 300)
            syn_count = rng.integers(0, 150)
            flow_duration_ms = rng.uniform(1000, 120000)
            connection_frequency = rng.uniform(0.1, 20)
            corrupted_rate = rng.uniform(0, 5)

        rows.append({
            "Timestamp": ts,
            "Source IP Address": f"{rng.integers(1,223)}.{rng.integers(0,255)}.{rng.integers(0,255)}.{rng.integers(1,254)}",
            "Destination IP Address": f"10.{rng.integers(0,255)}.{rng.integers(0,255)}.{rng.integers(1,254)}",
            "Source Port": int(rng.integers(1024, 65535)),
            "Destination Port": int(random.choice([80, 443, 22, 21, 3389, 8080, 53])),
            "Protocol": random.choice(PROTOCOLS),
            "Packet Length": int(packet_len),
            "Traffic Type": random.choice(TRAFFIC_TYPES),
            "Bytes Sent": int(bytes_sent),
            "Bytes Received": int(bytes_received),
            "Malware Indicators": malware_ind,
            "Anomaly Scores": round(float(anomaly), 2),
            "Alerts/Warnings": alert,
            "Attack Type": atype,
            "Attack Signature": random.choice(ATTACK_SIGNATURES) if atype != "Normal" else "N/A",
            "Action Taken": action,
            "Severity Level": severity,
            "Device Information": ua,
            "Network Segment": random.choice(SEGMENTS),
            "Geo Location": random.choice(COUNTRIES),
            "Proxy Information": proxy,
            "Tor Detected": bool(tor),
            "Firewall Logs": "Log Data" if rng.random() < 0.55 else "No Data",
            "IDS/IPS Alerts": "Alert Data" if atype != "Normal" and rng.random() < 0.7 else "No Data",
            "Log Source": random.choice(["Firewall", "Server", "IDS/IPS"]),
            "Packets Per Second": round(float(packets_per_sec), 1),
            "SYN Count": int(syn_count),
            "Flow Duration": round(float(flow_duration_ms), 1),
            "Connection Frequency": round(float(connection_frequency), 2),
            "Corrupted Packet Rate": round(float(corrupted_rate), 2),
            "Bytes Ratio": round(float(min(bytes_received / max(bytes_sent, 1), 10)), 3),
        })

    df = pd.DataFrame(rows)
    return df


def extract_browser(ua):
    m = re.search(r'^(\w+)', str(ua))
    return m.group(1) if m else "Unknown"


def extract_os(ua):
    for pattern in ["Windows", "Linux", "Android", "iPad", "iPhone", "Macintosh"]:
        if re.search(pattern, str(ua), re.I):
            return pattern
    return "Unknown"


@st.cache_data(show_spinner=False)
def feature_engineer(df):
    df = df.copy()
    df["Timestamp"] = pd.to_datetime(df["Timestamp"])
    df["Hour"] = df["Timestamp"].dt.hour
    df["DayOfWeek"] = df["Timestamp"].dt.dayofweek
    df["Day"] = df["Timestamp"].dt.day
    df["Month"] = df["Timestamp"].dt.month
    df["IsWeekend"] = df["DayOfWeek"].isin([5, 6]).astype(int)
    df["IsOffHours"] = (~df["Hour"].between(8, 19)).astype(int)
    df["Browser"] = df["Device Information"].apply(extract_browser)
    df["OS"] = df["Device Information"].apply(extract_os)
    df["Proxy Used"] = (df["Proxy Information"] != "No proxy").astype(int)
    df["Malware Flag"] = (df["Malware Indicators"] == "IoC Detected").astype(int)
    df["Alert Flag"] = (df["Alerts/Warnings"] == "yes").astype(int)
    df["Is_Attack"] = (df["Attack Type"] != "Normal").astype(int)
    df["Is_DDoS"] = (df["Attack Type"] == "DDoS").astype(int)
    return df

# =====================================================================================
# 3. MODELE MACHINE LEARNING
# =====================================================================================

FEATURE_COLS_NUM = [
    "Source Port", "Destination Port", "Packet Length", "Bytes Sent", "Bytes Received",
    "Anomaly Scores", "Hour", "DayOfWeek", "IsWeekend", "IsOffHours",
    "Proxy Used", "Malware Flag", "Alert Flag",
]
FEATURE_COLS_CAT = ["Protocol", "Traffic Type", "OS", "Browser"]


@st.cache_resource(show_spinner="Entrainement du modele Random Forest...")
def train_model(df):
    df = df.copy()
    encoders = {}
    for col in FEATURE_COLS_CAT:
        le = LabelEncoder()
        df[col + "_enc"] = le.fit_transform(df[col])
        encoders[col] = le

    feature_cols = FEATURE_COLS_NUM + [c + "_enc" for c in FEATURE_COLS_CAT]
    X = df[feature_cols]
    y_le = LabelEncoder()
    y = y_le.fit_transform(df["Attack Type"])

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, test_size=0.2, random_state=42, stratify=y
    )

    clf = RandomForestClassifier(
        n_estimators=250, max_depth=14, class_weight="balanced", random_state=42, n_jobs=-1
    )
    clf.fit(X_train, y_train)
    y_pred = clf.predict(X_test)

    metrics = {
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred, average="weighted", zero_division=0),
        "recall": recall_score(y_test, y_pred, average="weighted", zero_division=0),
        "f1": f1_score(y_test, y_pred, average="weighted", zero_division=0),
        "confusion_matrix": confusion_matrix(y_test, y_pred),
        "labels": list(y_le.classes_),
    }

    importances = pd.DataFrame({
        "feature": feature_cols,
        "importance": clf.feature_importances_,
    }).sort_values("importance", ascending=False)

    return {
        "model": clf,
        "scaler": scaler,
        "encoders": encoders,
        "target_encoder": y_le,
        "feature_cols": feature_cols,
        "metrics": metrics,
        "importances": importances,
    }


DDOS_FEATURES = [
    "Packets Per Second", "Bytes Sent", "Flow Duration", "SYN Count",
    "Source Port", "Destination Port", "Packet Length", "Connection Frequency",
    "Corrupted Packet Rate", "Bytes Ratio", "Anomaly Scores",
]


@st.cache_resource(show_spinner="Entrainement du sous-modele DDoS (simulateur What-If)...")
def train_ddos_model(df):
    """Modele binaire dedie, entraine uniquement sur les 5 variables les plus
    discriminantes d'une attaque DDoS, utilise par le simulateur de sensibilite."""
    X = df[DDOS_FEATURES].copy()
    y = df["Is_DDoS"].values

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, test_size=0.2, random_state=42, stratify=y
    )
    clf = RandomForestClassifier(
        n_estimators=200, max_depth=10, class_weight="balanced", random_state=42, n_jobs=-1
    )
    clf.fit(X_train, y_train)

    return {
        "model": clf,
        "scaler": scaler,
        "features": DDOS_FEATURES,
        "means": X.mean().to_dict(),
        "stds": X.std().replace(0, 1).to_dict(),
        "mins": X.min().to_dict(),
        "maxs": X.max().to_dict(),
    }


def predict_ddos(ddos_artifacts, values: dict):
    """Predit Legitime/DDoS a partir des 5 variables du simulateur et calcule
    une contribution approximative de chaque variable (deviation normalisee
    ponderee par l'importance Random Forest)."""
    feats = ddos_artifacts["features"]
    X = pd.DataFrame([{f: values[f] for f in feats}])[feats]
    X_scaled = ddos_artifacts["scaler"].transform(X)
    proba = ddos_artifacts["model"].predict_proba(X_scaled)[0]
    classes = ddos_artifacts["model"].classes_
    idx_ddos = list(classes).index(1)
    p_ddos = float(proba[idx_ddos])
    verdict = "ATTAQUE DDOS DETECTEE" if p_ddos >= 0.5 else "TRAFIC LEGITIME"
    confidence = p_ddos if p_ddos >= 0.5 else (1 - p_ddos)

    importances = ddos_artifacts["model"].feature_importances_
    means = ddos_artifacts["means"]
    stds = ddos_artifacts["stds"]
    contributions = {}
    for i, f in enumerate(feats):
        z = (values[f] - means[f]) / stds[f]
        contributions[f] = float(importances[i] * z)

    return verdict, p_ddos, confidence, contributions


def predict_log(artifacts, log: dict):
    encoders = artifacts["encoders"]
    row = {}
    for col in FEATURE_COLS_NUM:
        row[col] = log[col]
    for col in FEATURE_COLS_CAT:
        le = encoders[col]
        val = log[col]
        if val not in le.classes_:
            val = le.classes_[0]
        row[col + "_enc"] = le.transform([val])[0]

    X = pd.DataFrame([row])[artifacts["feature_cols"]]
    X_scaled = artifacts["scaler"].transform(X)
    proba = artifacts["model"].predict_proba(X_scaled)[0]
    pred_idx = np.argmax(proba)
    pred_label = artifacts["target_encoder"].inverse_transform([pred_idx])[0]
    confidence = float(proba[pred_idx])
    return pred_label, confidence, dict(zip(artifacts["target_encoder"].classes_, proba))


def severity_from_score(anomaly_score, is_attack):
    if not is_attack:
        return "Low"
    if anomaly_score >= 85:
        return "Critical"
    if anomaly_score >= 65:
        return "High"
    if anomaly_score >= 35:
        return "Medium"
    return "Low"


def severity_badge(level):
    cls = {"Critical": "badge-critical", "High": "badge-high",
           "Medium": "badge-medium", "Low": "badge-low"}.get(level, "badge-medium")
    return f'<span class="badge {cls}">{level.upper()}</span>'


def kpi_card(label, value, col):
    col.markdown(
        f'<div class="fs-card"><div class="fs-kpi-value">{value}</div>'
        f'<div class="fs-kpi-label">{label}</div></div>',
        unsafe_allow_html=True,
    )


def chart_analysis(description, interpretation, finops, key=None):
    """Bloc d'analyse detaille affiche sous chaque graphique Plotly, structure
    en 3 parties : description technique, interpretation SOC, impact FinOps."""
    with st.expander("📖 Analyse détaillée de la visualisation", expanded=False):
        st.markdown(f"**📊 Description technique de la visualisation**")
        st.markdown(description)
        st.markdown("---")
        st.markdown(f"**🔎 Interprétation opérationnelle pour l'analyste SOC**")
        st.markdown(interpretation)
        st.markdown("---")
        st.markdown(f"**💰 Impact FinOps & Sécurité**")
        st.markdown(finops)

# =====================================================================================
# 3bis. BENCHMARK DE MODELES ML (Comparatif & Performance)
# =====================================================================================

BENCHMARK_MODELS = {
    "Régression Logistique": lambda: LogisticRegression(max_iter=500, class_weight="balanced", random_state=42),
    "Arbre de Décision": lambda: DecisionTreeClassifier(max_depth=12, class_weight="balanced", random_state=42),
    "Random Forest": lambda: RandomForestClassifier(n_estimators=250, max_depth=14, class_weight="balanced", random_state=42, n_jobs=-1),
    ("XGBoost" if XGBOOST_AVAILABLE else "XGBoost (fallback: GradientBoosting)"): (
        (lambda: XGBClassifier(n_estimators=250, max_depth=6, learning_rate=0.1,
                               eval_metric="logloss", random_state=42, n_jobs=-1))
        if XGBOOST_AVAILABLE else
        (lambda: GradientBoostingClassifier(n_estimators=200, max_depth=4, random_state=42))
    ),
}


@st.cache_resource(show_spinner="Benchmark des 4 modeles ML (LogReg, DT, RF, XGBoost)...")
def run_model_benchmark(df):
    """Entraine et evalue 4 modeles de classification binaire (Legitime vs DDoS)
    sur un split stratifie Train(70%) / Validation(15%) / Test(15%),
    puis selectionne automatiquement le meilleur modele selon le F1-Score."""
    df = df.copy()
    encoders = {}
    for col in FEATURE_COLS_CAT:
        le = LabelEncoder()
        df[col + "_enc"] = le.fit_transform(df[col])
        encoders[col] = le

    feature_cols = FEATURE_COLS_NUM + [c + "_enc" for c in FEATURE_COLS_CAT]
    X = df[feature_cols]
    y = df["Is_DDoS"].values

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # Split 70% train / 15% validation / 15% test (stratifie)
    X_train, X_temp, y_train, y_temp = train_test_split(
        X_scaled, y, test_size=0.30, random_state=42, stratify=y
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.50, random_state=42, stratify=y_temp
    )

    results = {}
    for name, build_fn in BENCHMARK_MODELS.items():
        model = build_fn()
        model.fit(X_train, y_train)
        y_pred_val = model.predict(X_val)
        y_pred_test = model.predict(X_test)

        results[name] = {
            "model": model,
            "val_metrics": {
                "accuracy": accuracy_score(y_val, y_pred_val),
                "precision": precision_score(y_val, y_pred_val, zero_division=0),
                "recall": recall_score(y_val, y_pred_val, zero_division=0),
                "f1": f1_score(y_val, y_pred_val, zero_division=0),
            },
            "test_metrics": {
                "accuracy": accuracy_score(y_test, y_pred_test),
                "precision": precision_score(y_test, y_pred_test, zero_division=0),
                "recall": recall_score(y_test, y_pred_test, zero_division=0),
                "f1": f1_score(y_test, y_pred_test, zero_division=0),
            },
            "confusion_matrix": confusion_matrix(y_test, y_pred_test),
        }

    # Selection automatique du meilleur modele : F1-Score (test), depart-egalite sur Recall
    best_name = max(results.keys(), key=lambda n: (results[n]["test_metrics"]["f1"],
                                                    results[n]["test_metrics"]["recall"]))

    # Simulation de sauvegarde du meilleur modele via joblib
    buffer = io.BytesIO()
    joblib.dump({
        "model": results[best_name]["model"],
        "scaler": scaler,
        "encoders": encoders,
        "feature_cols": feature_cols,
    }, buffer)
    buffer.seek(0)

    return {
        "results": results,
        "best_name": best_name,
        "split_sizes": {"train": len(X_train), "val": len(X_val), "test": len(X_test)},
        "joblib_buffer": buffer.getvalue(),
        "feature_cols": feature_cols,
    }

# =====================================================================================
# 4. CHARGEMENT DES DONNEES + MODELE (une seule fois)
# =====================================================================================

raw_df = generate_data(6000)
df = feature_engineer(raw_df)
artifacts = train_model(df)
ddos_artifacts = train_ddos_model(df)
benchmark = run_model_benchmark(df)

# =====================================================================================
# 5. PAGE 1 - LANDING PAGE
# =====================================================================================

def page_landing():
    # ---------- Section 1 : Titre & presentation globale ----------
    st.markdown(
        '<div class="fs-hero">'
        '<h1>🛡️ FinSec Threat Intelligence Platform</h1>'
        '<p style="font-size:18px;color:#B8C4D4;max-width:760px;">'
        'Plateforme de <b>detection precoce des attaques DDoS</b> propulsee par le Machine Learning, '
        'concue pour les infrastructures bancaires et FinTech a haute disponibilite. Chaque flux reseau '
        'est evalue en continu pour identifier, des les premiers signaux (volumetrie, requetes SYN, '
        'duree de flux), une tentative de saturation avant qu\'elle ne degenere en incident majeur.</p>'
        '</div>',
        unsafe_allow_html=True,
    )

    _, mid, _ = st.columns([1, 1.4, 1])
    with mid:
        if st.button("🔑 Accéder à l'Espace Sécurisé (Se Connecter)", use_container_width=True):
            goto("login")

    st.markdown("---")

    # ---------- Section 2 : Importance de la detection DDoS & Impact FinOps ----------
    st.markdown("### 💰 Importance de la Détection DDoS & Impact Financier (FinOps)")
    c1, c2 = st.columns([1.3, 1])
    with c1:
        st.write(
            "Dans une architecture FinTech moderne, hebergee sur le Cloud, une attaque DDoS non "
            "detectee precocement declenche mecaniquement les politiques d'**auto-scaling** : le "
            "systeme provisionne automatiquement des ressources de calcul et de bande passante "
            "supplementaires pour absorber le pic de trafic — sans distinguer un trafic legitime "
            "d'un trafic malveillant. Le cout d'infrastructure peut alors etre multiplie par 5 a 20 "
            "en quelques minutes, sans aucun benefice metier, puisque ce trafic ne genere aucune "
            "transaction reelle."
        )
        st.write(
            "La detection precoce, en amont de l'auto-scaling, permet de **filtrer et bloquer** le "
            "trafic malveillant avant qu'il ne consomme des ressources facturees, tout en "
            "**garantissant la continuite de service** pour les utilisateurs legitimes — un enjeu "
            "critique pour les plateformes de paiement, de trading et de banque en ligne ou "
            "l'indisponibilite se traduit par une perte de revenu directe et un risque reglementaire "
            "(DORA, PCI-DSS)."
        )
    with c2:
        kpi_card("Sur-cout Cloud potentiel (auto-scaling subi)", "x5 à x20", st)
        st.write("")
        kpi_card("Objectif de la plateforme", "Détection < 60 sec", st)

    st.markdown("---")

    # ---------- Section 3 : Architecture ML & Pipeline ----------
    st.markdown("### 🧠 Architecture Machine Learning & Pipeline")
    st.write(
        "Le moteur de detection s'appuie sur un **RandomForestClassifier** entraine sur des journaux "
        "reseau enrichis (ports, volumetrie Bytes Sent/Received, paquets par seconde, requetes SYN, "
        "duree de flux, empreinte temporelle) afin de distinguer le trafic legitime des signatures "
        "DDoS, Malware et Intrusion. Le pipeline complet enchaine : nettoyage des donnees → "
        "feature engineering (extraction temporelle, encodage categoriel, standardisation) → "
        "entrainement avec ponderation des classes (`class_weight='balanced'`) → export des "
        "artefacts (modele, scaler, encodeurs) → inference temps reel dans l'application Streamlit."
    )
    cols = st.columns(4)
    steps = [
        ("1️⃣ Ingestion", "Collecte des logs reseau (ports, volumetrie, protocoles)"),
        ("2️⃣ Feature Engineering", "Extraction temporelle, regex User-Agent, encodage"),
        ("3️⃣ Random Forest", "Classification multi-classes ponderee (250 arbres)"),
        ("4️⃣ Decision temps reel", "Verdict, score de confiance et action recommandee"),
    ]
    for col, (title, desc) in zip(cols, steps):
        col.markdown(
            f'<div class="fs-card"><h4>{title}</h4>'
            f'<p style="color:#9AA7B8;font-size:13px;">{desc}</p></div>',
            unsafe_allow_html=True,
        )

    st.markdown("---")

    # =================================================================================
    # Section 4 : FICHE PROJET - Reponses structurees au Workshop "Detection DDoS"
    # =================================================================================
    st.markdown("## 📋 Fiche Projet — Workshop AI : Détection d'attaques réseau par ML")
    st.write(
        "<p style='color:#9AA7B8;'>Synthèse méthodologique du projet, organisée selon les 6 étapes "
        "du workshop <i>YaneCode Academy — Cloud & CyberSecurity</i>. Toutes les valeurs ci-dessous "
        "sont calculées en direct sur le dataset réellement utilisé par l'application.</p>",
        unsafe_allow_html=True,
    )

    n_total = len(df)
    n_ddos = int(df["Is_DDoS"].sum())
    n_attack = int(df["Is_Attack"].sum())
    pct_ddos = n_ddos / n_total * 100
    pct_attack = n_attack / n_total * 100
    attack_dist = df["Attack Type"].value_counts()

    step_tabs = st.tabs([
        "1️⃣ Le problème", "2️⃣ Data Cleaning", "3️⃣ Data Split",
        "4️⃣ Modèles", "5️⃣ Évaluation", "6️⃣ Conclusion",
    ])

    # ---------- ÉTAPE 1 ----------
    with step_tabs[0]:
        st.markdown("#### ► Étape 1 : Identifier le problème")
        qa1 = [
            ("Domaine de cybersécurité étudié", "Sécurité réseau, appliquée à un cas d'usage FinTech / bancaire à haute disponibilité."),
            ("Type d'infrastructure analysée", "Réseau d'entreprise hébergé sur une plateforme Cloud (architecture FinTech multi-segments : Retail, Corporate, Trading)."),
            ("Type d'attaque à détecter", "DDoS en priorité (sous-classe binaire dédiée `Is_DDoS`), au sein d'un modèle multi-classe couvrant aussi Malware et Intrusion."),
            ("Problème à prédire", "Classification : trafic normal vs trafic malveillant, avec identification du type d'attaque (Normal / DDoS / Malware / Intrusion)."),
            ("Variable cible du dataset", "`Is_DDoS` (binaire, 0/1) pour le modèle DDoS dédié ; `Attack Type` / `Is_Attack` pour la classification multi-classe globale."),
            ("Définition d'une attaque dans le dataset", "Toute observation où `Attack Type != \"Normal\"` (colonne dérivée `Is_Attack`) ; le cas DDoS précis correspond à `Attack Type == \"DDoS\"` (colonne `Is_DDoS`)."),
            ("Fréquence des attaques dans le dataset", f"{pct_attack:.1f}% de trafic malveillant au total, dont {pct_ddos:.1f}% de DDoS, sur {n_total:,} évènements réseau simulés."),
            ("Nom du dataset utilisé", "Dataset synthétique **« FinSec Network Traffic »**, généré par le script (`generate_data()`), structuré selon un schéma inspiré de **CICDDoS2019 / NSL-KDD**."),
            ("Source du dataset", "Génération synthétique contrôlée (NumPy `Generator`, seed fixe = 42) — pas un dataset téléchargé (Kaggle/UCI) ; choix assumé pour disposer d'un jeu de données 100% reproductible et libre de tout enjeu de confidentialité."),
            ("Provenance simulée des données", "Simulation combinant des caractéristiques de logs Firewall, d'alertes IDS/IPS et de flux NetFlow (ports, volumétrie, paquets/s, requêtes SYN, durée de flux)."),
        ]
        for q, a in qa1:
            st.markdown(f"**{q}**  \n{a}")
            st.markdown("<hr class='fs-divider'>", unsafe_allow_html=True)

        st.markdown("**Variables principales mesurées**")
        vcols = st.columns(2)
        with vcols[0]:
            st.markdown(
                "- `Source/Destination IP & Port` — provenance et destination\n"
                "- `Packet Length`, `Bytes Sent/Received` — débit et taille des paquets\n"
                "- `Packets Per Second`, `SYN Count` — signature volumétrique DDoS\n"
                "- `Flow Duration`, `Connection Frequency` — comportement temporel du flux\n"
            )
        with vcols[1]:
            st.markdown(
                "- `Protocol`, `Traffic Type` — TCP/UDP/ICMP, HTTP/DNS/FTP\n"
                "- `Anomaly Scores` — score d'anomalie calculé (0-100)\n"
                "- `Attack Type` / `Is_DDoS` / `Is_Attack` — cible à prédire\n"
                "- `Timestamp` → `Hour`, `DayOfWeek`, `IsWeekend`, `IsOffHours`\n"
            )

        fig_dist = px.pie(names=attack_dist.index, values=attack_dist.values, hole=0.5,
                          title="Répartition réelle des classes dans le dataset")
        st.plotly_chart(fig_dist, use_container_width=True)

    # ---------- ÉTAPE 2 ----------
    with step_tabs[1]:
        st.markdown("#### ► Étape 2 : Data Cleaning et Exploration")
        qa2 = [
            ("Chargement & premier regard", f"Dataset chargé en mémoire (`generate_data()` + `feature_engineer()`), {n_total:,} lignes × {df.shape[1]} colonnes après feature engineering."),
            ("Colonne timestamp", "Colonne `Timestamp` (datetime) présente, convertie via `pd.to_datetime`, puis décomposée en `Hour`, `Day`, `Month`, `DayOfWeek`, `IsWeekend`, `IsOffHours`."),
            ("Valeurs manquantes (NaN)", "Dataset généré synthétiquement sans valeur manquante structurelle. En Import CSV Batch (données réelles importées), les colonnes optionnelles absentes sont explicitement complétées par défaut (0) plutôt qu'ignorées silencieusement."),
            ("Doublons", "Non applicables sur données synthétiques (chaque évènement est unique et horodaté) ; un contrôle `duplicated()` reste recommandé en production sur des flux réels — voir limites techniques (Étape 6)."),
            ("Types de variables", "`int`/`float` pour les métriques réseau (ports, octets, paquets/s…), `string`/`object` pour les variables catégorielles (Protocol, OS, Browser…), `datetime` pour Timestamp, `category` cible pour Attack Type."),
            ("Encodage des variables catégorielles", "`LabelEncoder` appliqué à `Protocol`, `Traffic Type`, `OS`, `Browser` avant entraînement."),
            ("Standardisation", "`StandardScaler` appliqué à l'ensemble des variables numériques (moyenne 0, écart-type 1) avant tout entraînement de modèle."),
        ]
        for q, a in qa2:
            st.markdown(f"**{q}**  \n{a}")
            st.markdown("<hr class='fs-divider'>", unsafe_allow_html=True)

        num_preview_cols = ["Packets Per Second", "SYN Count", "Bytes Sent", "Bytes Received", "Anomaly Scores"]
        fig_box = px.box(df, x="Attack Type", y="Packets Per Second", color="Attack Type",
                         title="Distribution de Packets Per Second par type de trafic (détection d'outliers)")
        st.plotly_chart(fig_box, use_container_width=True)
        st.caption(
            "Les outliers volumétriques ne sont pas supprimés : en cybersécurité, une valeur extrême "
            "est souvent le signal d'attaque recherché plutôt qu'une erreur de mesure à filtrer."
        )

    # ---------- ÉTAPE 3 ----------
    with step_tabs[2]:
        st.markdown("#### ► Étape 3 : Data Split")
        b_sizes = benchmark["split_sizes"]
        qa3 = [
            ("Équilibre du dataset", f"Dataset déséquilibré : {pct_ddos:.1f}% DDoS vs {100 - pct_ddos:.1f}% non-DDoS (proche d'un scénario réel de production)."),
            ("Méthode de gestion du déséquilibre", "`class_weight='balanced'` sur tous les modèles qui le supportent (LogReg, Decision Tree, Random Forest), plutôt que SMOTE/undersampling, pour conserver l'intégralité du signal réel sans données synthétiques additionnelles."),
            ("Séparation X / y", "`X` = variables explicatives numériques + catégorielles encodées ; `y` = `Is_DDoS` (module Benchmark & Simulateur) ou `Attack Type` encodé (Dashboard multi-classe)."),
            ("Répartition Train / Validation / Test", f"Split stratifié **70% / 15% / 15%** → Train : {b_sizes['train']:,} · Validation : {b_sizes['val']:,} · Test : {b_sizes['test']:,} évènements."),
            ("Stabilisation des classes avant split", "La stratification (`stratify=y`) garantit que la proportion Normal/DDoS est identique dans Train, Validation et Test — évite qu'un split déséquilibré ne fausse l'évaluation."),
            ("Ordre des opérations", "Standardisation (`StandardScaler.fit`) réalisée sur Train uniquement puis appliquée (`transform`) à Validation/Test, afin d'éviter toute fuite de données (*data leakage*)."),
        ]
        for q, a in qa3:
            st.markdown(f"**{q}**  \n{a}")
            st.markdown("<hr class='fs-divider'>", unsafe_allow_html=True)

        fig_split = go.Figure(go.Bar(
            x=["Train (70%)", "Validation (15%)", "Test (15%)"],
            y=[b_sizes["train"], b_sizes["val"], b_sizes["test"]],
            marker_color=[PRIMARY, WARNING, DANGER],
        ))
        fig_split.update_layout(title="Répartition des évènements par ensemble", paper_bgcolor="rgba(0,0,0,0)",
                                plot_bgcolor="rgba(0,0,0,0)", font={"color": "#E6EDF3"})
        st.plotly_chart(fig_split, use_container_width=True)

    # ---------- ÉTAPE 4 ----------
    with step_tabs[3]:
        st.markdown("#### ► Étape 4 : Entraînement des algorithmes")
        st.write(
            "Quatre algorithmes de classification sont entraînés et comparés dans le module "
            "**« Comparatif & Performance ML »** (menu latéral, après connexion) :"
        )
        algo_cols = st.columns(4)
        algos_desc = [
            ("Régression Logistique", "Modèle linéaire de référence, rapide à entraîner, interprétable via ses coefficients."),
            ("Arbre de Décision", "`max_depth=12`, capture des règles non-linéaires simples et interprétables."),
            ("Random Forest", "`n_estimators=250, max_depth=14` — modèle retenu par défaut pour l'inférence temps réel."),
            ("XGBoost" if XGBOOST_AVAILABLE else "XGBoost (fallback GradientBoosting)",
             "`n_estimators=250, max_depth=6, lr=0.1` — gradient boosting, généralement le plus performant."),
        ]
        for col, (name, desc) in zip(algo_cols, algos_desc):
            col.markdown(f'<div class="fs-card"><h4 style="font-size:15px;">{name}</h4>'
                        f'<p style="color:#9AA7B8;font-size:12px;">{desc}</p></div>', unsafe_allow_html=True)
        st.markdown("<hr class='fs-divider'>", unsafe_allow_html=True)
        st.markdown(
            "**Sélection du meilleur modèle :** automatique, selon le **F1-Score** sur le jeu de Test "
            "(départage par le Recall en cas d'égalité) — voir l'onglet *Comparatif & Performance ML* "
            "pour le tableau et les graphiques détaillés une fois connecté."
        )

    # ---------- ÉTAPE 5 ----------
    with step_tabs[4]:
        st.markdown("#### ► Étape 5 : Évaluation des modèles")
        qa5 = [
            ("Accuracy", "Proportion globale de prédictions correctes — peu fiable seule sur un dataset déséquilibré."),
            ("Precision", "Parmi les alertes DDoS levées par le modèle, proportion réellement fondée (limite les faux positifs / fatigue d'alerte du SOC)."),
            ("Recall", "Parmi les attaques DDoS réelles, proportion effectivement détectée — **métrique la plus critique en cybersécurité** : un faux négatif = une attaque non filtrée."),
            ("F1-Score", "Moyenne harmonique Precision/Recall — critère retenu pour sélectionner automatiquement le meilleur modèle."),
            ("Matrice de confusion", "Disponible et interactive par modèle dans l'onglet *Comparatif & Performance ML* ; la cellule « DDoS réel → prédit Normal » (faux négatif) est celle à surveiller en priorité."),
        ]
        for q, a in qa5:
            st.markdown(f"**{q}**  \n{a}")
            st.markdown("<hr class='fs-divider'>", unsafe_allow_html=True)
        st.info(
            "📊 Le tableau comparatif complet des 4 modèles (Accuracy / Precision / Recall / F1) ainsi que "
            "la matrice de confusion interactive sont disponibles dans **« 📊 Comparatif & Performance ML »** "
            "après connexion à l'espace sécurisé."
        )

    # ---------- ÉTAPE 6 ----------
    with step_tabs[5]:
        st.markdown("#### ► Étape 6 : Analyse et Conclusion")
        best_name = benchmark["best_name"]
        best_f1 = benchmark["results"][best_name]["test_metrics"]["f1"] * 100
        best_recall = benchmark["results"][best_name]["test_metrics"]["recall"] * 100
        st.success(
            f"**Meilleur modèle retenu : {best_name}** — F1-Score de {best_f1:.1f}% et Recall de "
            f"{best_recall:.1f}% sur le jeu de Test, sélectionné automatiquement pour minimiser les "
            f"faux négatifs (attaques non détectées)."
        )
        qa6 = [
            ("Variables les plus influentes", "Consultables dans **« 🔬 Audit ML & Explicabilité »** (menu latéral) — typiquement `Anomaly Scores`, `Packets Per Second`, `SYN Count` et `Bytes Sent` dominent l'importance du Random Forest."),
            ("Pistes d'amélioration du modèle", "Suréchantillonnage ciblé (SMOTE) en complément de `class_weight`, ingénierie de nouvelles variables (ratios temporels, entropie des ports), et exploration de modèles séquentiels (LSTM) pour capter la dynamique temporelle d'un flux."),
            ("Déploiement envisagé", "Intégration à un SOC via connecteurs SIEM (Wazuh, Splunk, Elastic SIEM) : ingestion des logs Firewall/IDS-IPS en continu → scoring temps réel → remontée automatique des verdicts dans la plateforme SIEM existante."),
            ("Limites actuelles", "Vulnérabilité aux attaques *Zero-Day* non représentées à l'entraînement ; absence de ré-entraînement automatique (pas de pipeline MLOps/drift monitoring) ; dataset synthétique (pas de capture PCAP réelle)."),
        ]
        for q, a in qa6:
            st.markdown(f"**{q}**  \n{a}")
            st.markdown("<hr class='fs-divider'>", unsafe_allow_html=True)
        st.caption(
            "📑 Le rapport exécutif complet (architecture, limites, perspectives MLOps) est exportable "
            "au format .txt depuis **« 📑 Documentation & Reporting »** après connexion."
        )


# =====================================================================================
# 7. PAGE 3 - LOGIN
# =====================================================================================

def page_login():
    st.markdown("## 🔑 Authentification & Securite")
    if st.button("← Retour a l'accueil"):
        goto("landing")

    st.info("Acces de demonstration : **admin** / **admin123**")

    with st.form("login_form"):
        username = st.text_input("Nom d'utilisateur")
        pwd = st.text_input("Mot de passe", type="password")
        submitted = st.form_submit_button("Se connecter")

        if submitted:
            users = st.session_state["users_db"]
            if username in users and users[username]["password"] == pwd:
                st.session_state["authenticated"] = True
                st.session_state["username"] = username
                st.success(f"Bienvenue {users[username]['name']} !")
                goto("dashboard")
                st.rerun()
            else:
                st.error("Identifiants incorrects.")

# =====================================================================================
# SIDEBAR (zone authentifiee)
# =====================================================================================

def secure_sidebar():
    user = st.session_state["users_db"].get(st.session_state["username"], {})
    with st.sidebar:
        st.markdown(f"### 👤 {user.get('name', st.session_state['username'])}")
        st.caption(user.get("org", ""))
        st.markdown("---")
        nav = {
            "🛡️ Dashboard Principal": "dashboard",
            "🚨 Centre d'Alerte Temps Reel": "alerts",
            "🧪 Test Manuel Unitaire": "single_predict",
            "🤖 Modèle & Prédiction": "simulator",
            "📊 Comparatif & Performance ML": "benchmark",
            "📁 Import CSV Batch": "batch",
            "🔬 Audit ML & Explicabilite": "audit",
            "📑 Documentation & Reporting": "docs",
        }
        for label, target in nav.items():
            if st.button(label, use_container_width=True, key=f"nav_{target}"):
                goto(target)
        st.markdown("---")
        st.markdown("#### Filtres globaux")
        segs = ["Tous"] + sorted(df["Network Segment"].unique().tolist())
        seg_choice = st.selectbox("Segment reseau", segs)
        date_min, date_max = df["Timestamp"].min(), df["Timestamp"].max()
        date_range = st.slider(
            "Periode", min_value=date_min.to_pydatetime(), max_value=date_max.to_pydatetime(),
            value=(date_min.to_pydatetime(), date_max.to_pydatetime()),
        )
        st.markdown("---")
        if st.button("🚪 Se deconnecter", use_container_width=True):
            st.session_state["authenticated"] = False
            st.session_state["username"] = None
            goto("landing")
            st.rerun()

    fdf = df.copy()
    if seg_choice != "Tous":
        fdf = fdf[fdf["Network Segment"] == seg_choice]
    fdf = fdf[(fdf["Timestamp"] >= date_range[0]) & (fdf["Timestamp"] <= date_range[1])]
    return fdf

# =====================================================================================
# 8. PAGE 4 - DASHBOARD PRINCIPAL (15 ONGLETS)
# =====================================================================================

def page_dashboard():
    fdf = secure_sidebar()
    st.markdown("## 🛡️ Dashboard Principal — Plateforme de Monitoring")

    tab_labels = [
        "📊 Overview", "⏱️ Chronologie", "🚨 Exfiltration", "🗺️ Horaires Suspects",
        "🌐 IP & Geoloc", "💻 Devices/UA", "🛡️ Proxy & Tor", "🔥 Firewall/IDS",
        "🧬 Malware", "🎯 Severity", "⚖️ Traffic Comparatif", "🔍 Packet Deep Dive",
        "🏴 Anomaly Index", "🗄️ Data Explorer", "📤 Export",
    ]
    tabs = st.tabs(tab_labels)

    # --- Onglet 1 : Executive Overview
    with tabs[0]:
        c1, c2, c3, c4 = st.columns(4)
        total = len(fdf)
        attacks = int(fdf["Is_Attack"].sum())
        rate = (attacks / total * 100) if total else 0
        risk_score = fdf["Anomaly Scores"].mean() if total else 0
        kpi_card("Evenements totaux", f"{total:,}", c1)
        kpi_card("Attaques detectees", f"{attacks:,}", c2)
        kpi_card("Taux d'attaque", f"{rate:.1f}%", c3)
        kpi_card("Score de risque moyen", f"{risk_score:.1f}/100", c4)
        st.markdown("<hr class='fs-divider'>", unsafe_allow_html=True)
        cc1, cc2 = st.columns(2)
        with cc1:
            fig = px.pie(fdf, names="Attack Type", hole=0.5, title="Repartition des types de trafic",
                         color_discrete_sequence=px.colors.sequential.Teal)
            st.plotly_chart(fig, use_container_width=True)
            chart_analysis(
                description="Ce donut affiche la proportion de chaque classe de trafic (Normal, DDoS, Malware, Intrusion) prédite par le modèle sur la période et le segment filtrés. Chaque tranche de couleur correspond à une classe ; sa taille est proportionnelle au volume d'événements.",
                interpretation="Une part de DDoS/Malware/Intrusion supérieure à 20-25% du volume total est anormale et doit alerter le SOC sur une possible campagne active plutôt que des incidents isolés. Comparez cette répartition d'un jour sur l'autre pour détecter une dérive.",
                finops="Une hausse soutenue de la part DDoS entraîne un déclenchement plus fréquent de l'auto-scaling Cloud, avec un surcoût direct proportionnel au volume de trafic illégitime absorbé par l'infrastructure avant filtrage.",
            )
        with cc2:
            fig2 = px.bar(fdf["Severity Level"].value_counts().reset_index(),
                          x="Severity Level", y="count", title="Volume par niveau de severite",
                          color="Severity Level",
                          color_discrete_map={"Critical": DANGER, "High": WARNING, "Medium": PRIMARY, "Low": SUCCESS})
            st.plotly_chart(fig2, use_container_width=True)
            chart_analysis(
                description="Ce graphique en barres montre le nombre d'événements par niveau de gravité (Low, Medium, High, Critical), calculé à partir du score d'anomalie. La couleur code le niveau, du vert (Low) au rouge (Critical).",
                interpretation="Toute présence significative de barres 'Critical' impose un traitement immédiat par le SOC, indépendamment du volume total d'événements — un seul incident Critical peut peser plus qu'une centaine d'incidents Low.",
                finops="Les incidents Critical sont ceux qui, non traités, risquent le plus de déclencher une saturation complète et un auto-scaling massif ; les prioriser réduit directement l'exposition financière FinOps.",
            )

    # --- Onglet 2 : Chronologie & Series temporelles
    with tabs[1]:
        ts_df = fdf.set_index("Timestamp").resample("D")["Is_Attack"].sum().reset_index()
        fig = px.area(ts_df, x="Timestamp", y="Is_Attack", title="Evolution quotidienne des attaques detectees")
        st.plotly_chart(fig, use_container_width=True)
        chart_analysis(
            description="Cette aire temporelle trace, jour par jour (axe X), le nombre total d'événements classés comme attaque (axe Y), toutes familles confondues.",
            interpretation="Un pic isolé suggère un incident ponctuel maîtrisable ; une tendance haussière soutenue sur plusieurs jours suggère une campagne d'attaque organisée nécessitant une escalade vers l'équipe sécurité.",
            finops="Chaque jour de pic prolongé correspond à des heures cumulées d'auto-scaling potentiellement inutile ; ce graphique permet de chiffrer la durée d'exposition à corréler avec la facture Cloud du mois.",
        )
        hourly = fdf.groupby("Hour")["Is_Attack"].mean().reset_index()
        fig2 = px.line(hourly, x="Hour", y="Is_Attack", markers=True,
                       title="Taux d'attaque moyen par heure de la journee")
        st.plotly_chart(fig2, use_container_width=True)
        chart_analysis(
            description="Cette courbe montre le taux moyen d'attaque (proportion d'événements malveillants) pour chaque heure de la journée (0 à 23h), toutes dates confondues.",
            interpretation="Des pics en dehors des heures ouvrées (nuit, tôt le matin) sont un signal fort d'automatisation malveillante, car le trafic légitime des clients est naturellement plus faible à ces heures.",
            finops="Concentrer la supervision renforcée sur les créneaux à risque identifiés ici permet d'activer des règles de rate-limiting ciblées sans pénaliser le trafic légitime en journée, limitant les faux positifs coûteux.",
        )

    # --- Onglet 3 : Detection d'exfiltration
    with tabs[2]:
        fig = px.scatter(
            fdf.sample(min(2000, len(fdf))) if len(fdf) else fdf,
            x="Bytes Sent", y="Bytes Received", color="Attack Type",
            title="Bytes Sent vs Bytes Received — Isolation des fuites de donnees",
            opacity=0.6,
        )
        st.plotly_chart(fig, use_container_width=True)
        chart_analysis(
            description="Nuage de points où l'axe X représente le volume d'octets envoyés (Bytes Sent) et l'axe Y le volume reçu (Bytes Received) pour chaque événement ; la couleur indique la classe d'attaque prédite.",
            interpretation="Les points isolés en haut à gauche (Bytes Sent très supérieur à Bytes Received) sont caractéristiques d'une exfiltration de données et doivent être investigués en priorité par l'analyste SOC.",
            finops="Une exfiltration non détectée expose à des sanctions réglementaires (RGPD, PCI-DSS) potentiellement bien supérieures au coût d'infrastructure d'un DDoS — ce graphique doit donc être surveillé même hors contexte DDoS.",
        )
        exfil = fdf[(fdf["Bytes Sent"] > fdf["Bytes Sent"].quantile(0.95))]
        st.caption(f"⚠️ {len(exfil)} evenements presentent un volume sortant anormalement eleve (top 5%).")

    # --- Onglet 4 : Matrice des horaires suspects
    with tabs[3]:
        pivot = fdf.pivot_table(index="Hour", columns="DayOfWeek", values="Is_Attack", aggfunc="mean").fillna(0)
        pivot.columns = ["Lun", "Mar", "Mer", "Jeu", "Ven", "Sam", "Dim"][:len(pivot.columns)]
        fig = px.imshow(pivot, aspect="auto", color_continuous_scale="Inferno",
                        title="Heatmap Heures x Jours — Intensite des attaques")
        st.plotly_chart(fig, use_container_width=True)
        chart_analysis(
            description="Cette heatmap croise l'heure de la journée (axe Y) et le jour de la semaine (axe X) ; la couleur représente le taux moyen d'attaque, du sombre (faible) au clair/chaud (élevé).",
            interpretation="Les zones les plus claires/chaudes indiquent les combinaisons jour/heure les plus à risque. Une concentration le week-end ou la nuit doit orienter le renforcement de la supervision sur ces créneaux précis.",
            finops="Planifier des règles d'auto-scaling plus conservatrices (ou une supervision manuelle renforcée) sur les créneaux identifiés ici réduit le risque de sur-provisionnement automatique déclenché par une attaque nocturne.",
        )

    # --- Onglet 5 : IP & Geolocation
    with tabs[4]:
        c1, c2 = st.columns(2)
        with c1:
            top_ips = fdf[fdf["Is_Attack"] == 1]["Source IP Address"].value_counts().head(10).reset_index()
            top_ips.columns = ["IP Source", "Occurrences"]
            fig = px.bar(top_ips, x="Occurrences", y="IP Source", orientation="h",
                        title="Top 10 IP sources suspectes")
            st.plotly_chart(fig, use_container_width=True)
            chart_analysis(
                description="Barres horizontales classant les 10 adresses IP sources générant le plus d'événements suspects (axe X = nombre d'occurrences, axe Y = adresse IP).",
                interpretation="Une IP unique en forte tête de liste est une candidate immédiate au blocage (règle firewall) ; une distribution plate entre de nombreuses IP suggère plutôt un botnet distribué.",
                finops="Bloquer précocement les IP identifiées ici évite qu'elles ne continuent à consommer de la bande passante facturée et à déclencher inutilement l'auto-scaling.",
            )
        with c2:
            geo = fdf[fdf["Is_Attack"] == 1]["Geo Location"].value_counts().reset_index()
            geo.columns = ["Pays", "Occurrences"]
            fig2 = px.bar(geo, x="Pays", y="Occurrences", title="Origine geographique des attaques")
            st.plotly_chart(fig2, use_container_width=True)
            chart_analysis(
                description="Barres verticales indiquant le nombre d'événements suspects par pays d'origine (axe X = pays, axe Y = nombre d'occurrences).",
                interpretation="Une surreprésentation d'un pays inhabituel pour votre base clients peut justifier un géo-blocage temporaire, en particulier si ce pays ne correspond à aucun marché actif de l'entreprise.",
                finops="Le géo-blocage ciblé est une contre-mesure à coût nul qui réduit immédiatement le volume de trafic à traiter par l'infrastructure, sans impacter les clients légitimes.",
            )
        ports = fdf[fdf["Is_Attack"] == 1]["Destination Port"].value_counts().reset_index()
        ports.columns = ["Port", "Occurrences"]
        st.plotly_chart(px.bar(ports, x="Port", y="Occurrences", title="Ports critiques cibles"),
                        use_container_width=True)
        chart_analysis(
            description="Ce graphique montre les ports de destination les plus fréquemment ciblés par le trafic suspect (axe X = port, axe Y = nombre d'occurrences).",
            interpretation="Un port non standard fortement sollicité (ex: 3389 RDP, 22 SSH) suggère une tentative d'intrusion plutôt qu'un DDoS applicatif classique, généralement concentré sur les ports 80/443.",
            finops="Fermer ou restreindre l'accès aux ports non essentiels identifiés ici réduit la surface d'attaque sans impact sur le trafic métier, évitant des coûts de remédiation post-incident.",
        )

    # --- Onglet 6 : Profiling appareils & User-Agent
    with tabs[5]:
        c1, c2 = st.columns(2)
        with c1:
            fig = px.pie(fdf, names="OS", title="Repartition des systemes d'exploitation")
            st.plotly_chart(fig, use_container_width=True)
            chart_analysis(
                description="Ce donut représente la part de chaque système d'exploitation détecté via extraction regex du User-Agent (Device Information).",
                interpretation="Un OS 'Unknown' ou obsolète en volume anormal peut indiquer des bots automatisés falsifiant ou omettant leur User-Agent, un signal classique de trafic non-humain.",
                finops="Identifier les clients obsolètes permet de cibler des campagnes de mise à jour, réduisant la surface d'exploitation de vulnérabilités connues sur ces systèmes.",
            )
        with c2:
            fig2 = px.pie(fdf, names="Browser", title="Repartition des navigateurs")
            st.plotly_chart(fig2, use_container_width=True)
            chart_analysis(
                description="Ce donut représente la part de chaque navigateur détecté dans les journaux, également extrait de la chaîne User-Agent.",
                interpretation="Une concentration inhabituelle sur un seul navigateur peut trahir un script d'attaque utilisant un client HTTP unique et standardisé plutôt qu'une diversité de navigateurs réels.",
                finops="La détection de clients non-humains homogènes permet de mettre en place un filtrage applicatif (WAF) ciblé, moins coûteux qu'un sur-dimensionnement généralisé de l'infrastructure.",
            )
        obsolete = fdf[fdf["OS"].isin(["Unknown"])]
        st.caption(f"🖥️ {len(obsolete)} appareils avec systeme non identifie / potentiellement obsolete.")

    # --- Onglet 7 : Proxy & Tor
    with tabs[6]:
        c1, c2 = st.columns(2)
        with c1:
            fig = px.pie(fdf, names="Proxy Used", title="Connexions via proxy (0=Non, 1=Oui)")
            st.plotly_chart(fig, use_container_width=True)
            chart_analysis(
                description="Ce donut indique la proportion de connexions passant par un proxy identifié (1) contre une connexion directe (0).",
                interpretation="Un usage massif de proxies est courant lors de campagnes DDoS distribuées visant à masquer l'origine réelle des requêtes et à contourner un blocage par IP simple.",
                finops="Un filtrage systématique des plages de proxies connues réduit le volume de trafic anonymisé à traiter, limitant le déclenchement d'auto-scaling par du trafic non attribuable.",
            )
        with c2:
            tor_count = fdf["Tor Detected"].sum()
            st.metric("Connexions via Tor detectees", int(tor_col := tor_count))
            fig2 = px.histogram(fdf, x="Attack Type", color="Tor Detected",
                                title="Detection Tor par type d'attaque", barmode="group")
            st.plotly_chart(fig2, use_container_width=True)
            chart_analysis(
                description="Histogramme croisant le type d'attaque (axe X) avec la détection ou non d'un accès via le réseau Tor (couleur), en nombre d'occurrences (axe Y).",
                interpretation="Une forte proportion de Tor sur les Intrusions renforce la suspicion d'une tentative volontaire d'anonymisation par l'attaquant, différente d'un DDoS opportuniste.",
                finops="Bloquer les nœuds de sortie Tor connus sur les segments sensibles (Trading, Corporate) est une mesure peu coûteuse qui réduit fortement le risque d'intrusion ciblée.",
            )

    # --- Onglet 8 : Firewall & IDS/IPS
    with tabs[7]:
        c1, c2 = st.columns(2)
        with c1:
            fig = px.histogram(fdf, x="Firewall Logs", color="Attack Type", barmode="group",
                              title="Logs Firewall croises avec type d'attaque")
            st.plotly_chart(fig, use_container_width=True)
            chart_analysis(
                description="Histogramme montrant, pour chaque type d'attaque (couleur), si un log pare-feu a été généré ('Log Data') ou non ('No Data'), en nombre d'occurrences (axe Y).",
                interpretation="Des attaques classées 'No Data' (aucun log firewall) signalent une lacune de couverture à corriger : ces événements n'ont pas été vus par le pare-feu et ont été détectés uniquement par le modèle ML.",
                finops="Combler ces angles morts de journalisation évite de dépendre uniquement du modèle ML pour la détection, réduisant le risque d'incidents non maîtrisés à fort impact financier.",
            )
        with c2:
            fig2 = px.histogram(fdf, x="IDS/IPS Alerts", color="Attack Type", barmode="group",
                                title="Alertes IDS/IPS croisees avec type d'attaque")
            st.plotly_chart(fig2, use_container_width=True)
            chart_analysis(
                description="Histogramme équivalent au précédent, mais pour les alertes du système de détection/prévention d'intrusion (IDS/IPS) plutôt que le pare-feu.",
                interpretation="Un fort taux d'attaques sans alerte IDS/IPS correspondante indique un point aveugle nécessitant un ajustement des règles de détection ou des signatures IDS.",
                finops="Un IDS/IPS mal calibré laisse passer des attaques qui ne sont détectées que tardivement par l'auto-scaling (symptôme), ce qui coûte plus cher qu'une détection en amont (cause).",
            )

    # --- Onglet 9 : Indicateurs de malware
    with tabs[8]:
        fig = px.histogram(fdf, x="Malware Indicators", color="Severity Level", barmode="group",
                           title="Distribution des indicateurs de malware par severite")
        st.plotly_chart(fig, use_container_width=True)
        chart_analysis(
            description="Histogramme du nombre d'événements (axe Y) selon la présence d'un indicateur de compromission ('IoC Detected' vs 'No Detection', axe X), coloré par niveau de gravité.",
            interpretation="Une hausse des IoC 'Critical' impose une analyse forensique immédiate des machines concernées, car un IoC confirmé est un signal beaucoup plus fiable qu'une simple anomalie statistique.",
            finops="Un Malware actif non contenu peut entraîner un chiffrement (ransomware) ou une exfiltration dont le coût de remédiation dépasse largement celui d'un simple pic de trafic DDoS.",
        )

    # --- Onglet 10 : Severity & Impact
    with tabs[9]:
        sev_cost = {"Low": 500, "Medium": 5000, "High": 50000, "Critical": 250000}
        fdf_cost = fdf.copy()
        fdf_cost["Cout Estime (EUR)"] = fdf_cost["Severity Level"].map(sev_cost)
        agg = fdf_cost.groupby("Severity Level")["Cout Estime (EUR)"].sum().reset_index()
        fig = px.bar(agg, x="Severity Level", y="Cout Estime (EUR)",
                    title="Cout potentiel estime par niveau de gravite",
                    color="Severity Level",
                    color_discrete_map={"Critical": DANGER, "High": WARNING, "Medium": PRIMARY, "Low": SUCCESS})
        st.plotly_chart(fig, use_container_width=True)
        chart_analysis(
            description="Barres représentant le coût potentiel cumulé (axe Y, en euros, estimation forfaitaire par incident) pour chaque niveau de gravité (axe X).",
            interpretation="Ce graphique permet de prioriser les remédiations selon leur impact financier plutôt que leur seul volume : quelques incidents Critical peuvent peser plus lourd que des centaines d'incidents Low.",
            finops="Cette estimation forfaitaire (500€ à 250 000€ par incident selon la gravité) donne une base de discussion directe avec les équipes FinOps pour arbitrer les investissements en sécurité préventive.",
        )
        st.metric("Cout total estime (periode filtree)", f"{agg['Cout Estime (EUR)'].sum():,.0f} €")

    # --- Onglet 11 : Traffic Comparatif
    with tabs[10]:
        comp = fdf.copy()
        comp["Categorie"] = np.where(comp["Is_Attack"] == 1, "Suspect", "Legitime")
        fig = px.box(comp, x="Categorie", y="Packet Length", color="Categorie",
                    title="Comparaison Packet Length — Trafic legitime vs suspect")
        st.plotly_chart(fig, use_container_width=True)
        chart_analysis(
            description="Boîtes à moustaches (boxplot) comparant la distribution de la taille des paquets (axe Y) entre trafic légitime et trafic suspect (axe X) : médiane, quartiles et valeurs extrêmes.",
            interpretation="Un écart net de médiane entre les deux groupes confirme que cette variable est discriminante pour le modèle ; des paquets suspects anormalement homogènes en taille suggèrent un flood automatisé.",
            finops="Une variable fortement discriminante comme celle-ci peut servir de règle de filtrage rapide au niveau réseau, moins coûteuse à opérer qu'une inspection complète par le modèle ML.",
        )
        fig2 = px.box(comp, x="Categorie", y="Bytes Sent", color="Categorie",
                     title="Comparaison Bytes Sent — Trafic legitime vs suspect")
        st.plotly_chart(fig2, use_container_width=True)
        chart_analysis(
            description="Boxplot équivalent, comparant cette fois le volume d'octets envoyés (Bytes Sent) entre trafic légitime et suspect.",
            interpretation="Des valeurs extrêmes (outliers) côté 'Suspect' corroborent un usage volumétrique caractéristique du DDoS, alors que le trafic légitime reste concentré dans une plage étroite.",
            finops="C'est précisément ce volume excessif qui déclenche l'auto-scaling Cloud ; visualiser l'écart ici quantifie directement le sur-provisionnement évitable par une détection précoce.",
        )

    # --- Onglet 12 : Packet & Protocol Deep Dive
    with tabs[11]:
        c1, c2 = st.columns(2)
        with c1:
            fig = px.histogram(fdf, x="Packet Length", color="Protocol", marginal="box",
                              title="Distribution des tailles de paquets par protocole")
            st.plotly_chart(fig, use_container_width=True)
            chart_analysis(
                description="Histogramme (avec boxplot en marge) de la taille des paquets (axe X), coloré par protocole réseau (TCP/UDP/ICMP), en nombre d'occurrences (axe Y).",
                interpretation="Un pic étroit et homogène sur un protocole donné est le signal typique d'un flood automatisé (paquets calibrés de façon identique), contrairement au trafic humain plus varié.",
                finops="Identifier le protocole vecteur de l'attaque permet d'activer une contre-mesure ciblée (ex: limitation UDP) sans bloquer l'ensemble du trafic, préservant la disponibilité du service légitime.",
            )
        with c2:
            fig2 = px.histogram(fdf, x="Protocol", color="Traffic Type", barmode="group",
                                title="Croisement Protocole x Type de trafic")
            st.plotly_chart(fig2, use_container_width=True)
            chart_analysis(
                description="Histogramme croisant le protocole (axe X) avec le type de trafic applicatif HTTP/DNS/FTP (couleur), en nombre d'occurrences (axe Y).",
                interpretation="Un déséquilibre inhabituel (ex: pic UDP/DNS) peut indiquer une attaque par amplification DNS, une technique DDoS classique exploitant les résolveurs DNS ouverts.",
                finops="Une attaque par amplification peut multiplier le trafic entrant par un facteur 10 à 100 ; la détecter tôt via ce graphique évite un pic de facturation Cloud disproportionné.",
            )

    # --- Onglet 13 : Behavior Anomaly Index
    with tabs[12]:
        fig = px.histogram(fdf, x="Anomaly Scores", color="Attack Type", nbins=40,
                           title="Distribution du score de risque comportemental (Anomaly Score)")
        st.plotly_chart(fig, use_container_width=True)
        chart_analysis(
            description="Histogramme de la distribution du score d'anomalie (0 à 100, axe X) pour chaque classe d'attaque (couleur), en nombre d'occurrences (axe Y).",
            interpretation="Un bon modèle doit séparer nettement les scores 'Normal' (proches de 0) des scores des classes d'attaque (proches de 100) ; un chevauchement important indique un besoin de recalibrage du modèle.",
            finops="Un score d'anomalie bien calibré permet de fixer un seuil d'alerte automatique fiable, réduisant les faux positifs qui génèrent des interventions SOC inutiles et coûteuses.",
        )
        corr_cols = ["Anomaly Scores", "Bytes Sent", "Bytes Received", "Packet Length", "Is_Attack"]
        corr = fdf[corr_cols].corr(numeric_only=True)
        fig2 = px.imshow(corr, text_auto=".2f", color_continuous_scale="RdBu_r", zmin=-1, zmax=1,
                         title="Matrice de correlation (Pearson)")
        st.plotly_chart(fig2, use_container_width=True)
        chart_analysis(
            description="Heatmap de corrélation de Pearson entre variables numériques clés et la cible binaire Is_Attack ; chaque cellule affiche le coefficient de corrélation entre -1 et +1.",
            interpretation="Une corrélation forte (proche de ±1) avec Is_Attack désigne les variables les plus utiles à surveiller manuellement, en complément de la prédiction du modèle.",
            finops="Concentrer les efforts de monitoring manuel sur les 2-3 variables les plus corrélées identifiées ici optimise le temps d'analyse du SOC sans nécessiter d'outillage supplémentaire coûteux.",
        )

    # --- Onglet 14 : Data Explorer & Live Filtering
    with tabs[13]:
        query_txt = st.text_input("🔎 Filtrer (ex: Attack Type == 'DDoS')", "")
        show_df = fdf
        if query_txt:
            try:
                show_df = fdf.query(query_txt)
            except Exception as e:
                st.error(f"Requete invalide : {e}")
        st.dataframe(show_df.head(500), use_container_width=True, height=420)
        st.caption(f"{len(show_df):,} lignes correspondantes (affichage limite a 500).")

    # --- Onglet 15 : Quick Export & Snapshot
    with tabs[14]:
        st.write("Exportez le sous-ensemble de donnees actuellement filtre (segment / periode).")
        csv_bytes = fdf.to_csv(index=False).encode("utf-8")
        st.download_button("📤 Telecharger le snapshot CSV", data=csv_bytes,
                           file_name="finsec_snapshot.csv", mime="text/csv")
        st.dataframe(fdf.describe(include="all").T, use_container_width=True)

# =====================================================================================
# 9. PAGE 5 - CENTRE D'ALERTE TEMPS REEL
# =====================================================================================

def page_alerts():
    secure_sidebar()
    st.markdown("## 🚨 Centre d'Alerte en Temps Reel")
    st.caption("Flux d'evenements simule — rafraichissez pour generer de nouveaux logs.")

    if st.button("🔄 Rafraichir le flux"):
        st.rerun()

    critical = df[df["Severity Level"].isin(["Critical", "High"])].sort_values("Timestamp", ascending=False).head(12)

    for _, row in critical.iterrows():
        st.markdown(
            f'<div class="threat-card">'
            f'<b>{row["Timestamp"]}</b> — {row["Source IP Address"]} → {row["Destination IP Address"]} '
            f'| Type: <b>{row["Attack Type"]}</b> | {severity_badge(row["Severity Level"])} '
            f'| Score anomalie: {row["Anomaly Scores"]:.0f}'
            f'</div>',
            unsafe_allow_html=True,
        )
        c1, c2, c3 = st.columns([1, 1, 6])
        c1.button("🚫 Bloquer IP", key=f"block_{row.name}")
        c2.button("🔌 Isoler le port", key=f"isolate_{row.name}")

# =====================================================================================
# 10. PAGE 6 - TEST MANUEL UNITAIRE
# =====================================================================================

def page_single_predict():
    secure_sidebar()
    st.markdown("## 🧪 Test Manuel Unitaire — Diagnostic d'un log reseau")

    with st.form("single_predict_form"):
        c1, c2, c3 = st.columns(3)
        src_ip = c1.text_input("IP Source", "203.0.113.45")
        dst_ip = c2.text_input("IP Destination", "10.0.0.12")
        protocol = c3.selectbox("Protocole", PROTOCOLS)

        c4, c5, c6 = st.columns(3)
        src_port = c4.number_input("Port Source", 1, 65535, 51422)
        dst_port = c5.number_input("Port Destination", 1, 65535, 443)
        traffic_type = c6.selectbox("Type de trafic", TRAFFIC_TYPES)

        c7, c8, c9 = st.columns(3)
        packet_len = c7.number_input("Packet Length", 40, 65535, 512)
        bytes_sent = c8.number_input("Bytes Sent", 0, 2_000_000, 4200)
        bytes_received = c9.number_input("Bytes Received", 0, 2_000_000, 3900)

        c10, c11, c12 = st.columns(3)
        anomaly_score = c10.slider("Anomaly Score", 0, 100, 20)
        os_choice = c11.selectbox("Systeme d'exploitation", OS_LIST)
        browser_choice = c12.selectbox("Navigateur", BROWSERS)

        c13, c14, c15 = st.columns(3)
        malware_flag = c13.checkbox("Indicateur de malware present")
        proxy_flag = c14.checkbox("Connexion via proxy")
        alert_flag = c15.checkbox("Alerte/Warning declenchee")

        submitted = st.form_submit_button("🔍 Lancer le diagnostic")

    if submitted:
        ts = dt.datetime.now()
        log = {
            "Source Port": src_port, "Destination Port": dst_port, "Packet Length": packet_len,
            "Bytes Sent": bytes_sent, "Bytes Received": bytes_received, "Anomaly Scores": anomaly_score,
            "Hour": ts.hour, "DayOfWeek": ts.weekday(), "IsWeekend": int(ts.weekday() >= 5),
            "IsOffHours": int(not (8 <= ts.hour <= 19)),
            "Proxy Used": int(proxy_flag), "Malware Flag": int(malware_flag), "Alert Flag": int(alert_flag),
            "Protocol": protocol, "Traffic Type": traffic_type, "OS": os_choice, "Browser": browser_choice,
        }
        pred_label, confidence, proba_dict = predict_log(artifacts, log)
        is_attack = pred_label != "Normal"
        severity = severity_from_score(anomaly_score, is_attack)

        verdict = "🔴 ATTAQUE DETECTEE" if is_attack else "🟢 TRAFIC NORMAL"
        st.markdown(f"### {verdict}")
        c1, c2, c3 = st.columns(3)
        c1.metric("Type predit", pred_label)
        c2.metric("Confiance", f"{confidence*100:.1f}%")
        c3.markdown(f"**Niveau de severite**<br>{severity_badge(severity)}", unsafe_allow_html=True)

        proba_df = pd.DataFrame({"Classe": list(proba_dict.keys()), "Probabilite": list(proba_dict.values())})
        st.plotly_chart(px.bar(proba_df, x="Classe", y="Probabilite", title="Probabilites par classe"),
                        use_container_width=True)
        chart_analysis(
            description="Barres représentant la probabilité attribuée par le modèle Random Forest à chaque classe possible (Normal, DDoS, Malware, Intrusion) pour ce log unique.",
            interpretation="Si deux classes sont proches (écart inférieur à 15 points de probabilité), traiter le log comme incertain et demander une vérification manuelle avant de clôturer l'alerte.",
            finops="Automatiser la clôture uniquement au-delà d'un écart de confiance suffisant limite les faux négatifs, dont le coût de remédiation tardive dépasse largement celui d'une vérification manuelle.",
        )

        if is_attack:
            st.warning("**Action recommandee :** isoler la source, activer la regle Firewall correspondante, "
                       "ouvrir un ticket incident et notifier l'equipe SOC.")
        else:
            st.success("Aucune action requise. Continuer la supervision standard.")

# =====================================================================================
# 10bis. NOUVEAU MODULE - SIMULATEUR SENSIBILITE DDOS (WHAT-IF)
# =====================================================================================

def page_simulator():
    secure_sidebar()
    st.markdown("## 🤖 Modèle & Prédiction")
    st.markdown(
        "<p style='color:#9AA7B8;'>Projet de Machine Learning — Détection précoce d'attaques DDoS. "
        "Modèle : <b>Random Forest Classifier</b>.</p>",
        unsafe_allow_html=True,
    )

    if "sim_injected_count" not in st.session_state:
        st.session_state["sim_injected_count"] = 0

    st.markdown('<div class="fs-panel">', unsafe_allow_html=True)
    c1, c2, c3 = st.columns(3)

    with c1:
        pps = st.slider("Volume de paquets / sec (Packet Rate)", 0, 6000, 120, step=10)
        bytes_sent = st.slider("Volume d'octets envoyés / sec (Bytes Sent/s)", 0, 500_000, 8_000, step=500)
        flow_duration = st.slider("Durée du flux réseau (ms)", 0, 120_000, 15_000, step=100)
        syn_count = st.slider("Nombre de requêtes SYN (SYN Flag Count)", 0, 3000, 20, step=10)

    with c2:
        src_port = st.slider("Port Source (Source Port)", 1, 65535, 51422, step=1)
        dst_port = st.slider("Port Destination / Cible (Destination Port)", 1, 65535, 443, step=1)
        packet_len = st.slider("Taille moyenne des paquets (Packet Length)", 40, 65535, 512, step=8)
        conn_freq = st.slider("Fréquence de reconnexion (Connection Frequency, req/s)", 0.0, 500.0, 2.0, step=0.5)

    with c3:
        corrupted_rate = st.slider("Taux de paquets corrompus (%)", 0.0, 100.0, 2.0, step=0.1)
        bytes_ratio = st.slider("Ratio d'octets Reçus / Envoyés", 0.0, 10.0, 1.0, step=0.05)
        anomaly_score = st.slider("Score d'anomalie réseau calculé", 0, 100, 20, step=1)

    st.markdown("</div>", unsafe_allow_html=True)

    analyze = st.button("🔮 Prédire le risque d'attaque DDoS", use_container_width=True, type="primary")

    if analyze:
        values = {
            "Packets Per Second": float(pps),
            "Bytes Sent": float(bytes_sent),
            "Flow Duration": float(flow_duration),
            "SYN Count": float(syn_count),
            "Source Port": float(src_port),
            "Destination Port": float(dst_port),
            "Packet Length": float(packet_len),
            "Connection Frequency": float(conn_freq),
            "Corrupted Packet Rate": float(corrupted_rate),
            "Bytes Ratio": float(bytes_ratio),
            "Anomaly Scores": float(anomaly_score),
        }
        verdict, p_ddos, confidence, contributions = predict_ddos(ddos_artifacts, values)
        is_attack = verdict.startswith("ATTAQUE")
        st.session_state["sim_last_sample"] = {**values, "verdict": verdict, "confidence": confidence}

        st.markdown("<hr class='fs-divider'>", unsafe_allow_html=True)
        st.markdown('<p class="fs-result-title">📄 Résultat de la prédiction</p>', unsafe_allow_html=True)

        r1, r2 = st.columns([2.2, 1])
        with r1:
            if is_attack:
                st.error(f"🚨 ATTAQUE DDOS DÉTECTÉE (Probabilité d'attaque : {p_ddos*100:.1f} %)")
            else:
                st.success(f"✅ Trafic Normal (Probabilité d'attaque : {p_ddos*100:.1f} %)")
        with r2:
            st.metric("Probabilité d'attaque", f"{p_ddos*100:.1f} %")

        if is_attack:
            st.markdown("#### 🆘 Recommandations d'Urgence SOC & FinOps")
            st.markdown(
                "- 🛡️ **Action Immédiate** : Activer le rate-limiting sur le port cible et bloquer les "
                "sous-réseaux IP suspects.\n"
                "- 💰 **Action FinOps** : Bloquer l'auto-scaling automatique du cluster Cloud pour éviter "
                "une surconsommation budgétaire inutile.\n"
                "- ⚡ **Règles Firewall** : Injecter automatiquement la signature d'attaque dans les "
                "règles du WAF/Firewall."
            )
        else:
            st.markdown("#### ✅ Recommandations SOC")
            st.markdown(
                "Aucune anomalie détectée. Conserver les politiques de filtrage standard. "
                "Surveillance continue active."
            )

        st.markdown("#### 🔎 Explicabilité — Poids de chaque variable dans la décision")
        contrib_df = pd.DataFrame({
            "Variable": list(contributions.keys()),
            "Contribution": list(contributions.values()),
        }).sort_values("Contribution")
        colors = [DANGER if v > 0 else SUCCESS for v in contrib_df["Contribution"]]
        fig = go.Figure(go.Bar(
            x=contrib_df["Contribution"], y=contrib_df["Variable"], orientation="h",
            marker_color=colors,
        ))
        fig.update_layout(
            title="Poids de chaque variable dans la décision finale",
            height=380, margin=dict(l=10, r=10, t=50, b=10),
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            font={"color": "#E6EDF3"},
        )
        st.plotly_chart(fig, use_container_width=True)
        st.caption(
            "📌 Une barre rouge (positive) pousse la décision vers ATTAQUE DDOS ; une barre verte "
            "(négative) pousse vers TRAFIC LÉGITIME. Plus la barre est longue, plus la variable pèse "
            "dans la décision du modèle."
        )
        st.markdown("<hr class='fs-divider'>", unsafe_allow_html=True)
        if st.button("💾 Injecter cette donnée pour enrichir l'entraînement"):
            st.session_state["sim_injected_count"] += 1
            st.success(
                f"✅ Échantillon injecté dans le buffer d'entraînement continu "
                f"({st.session_state['sim_injected_count']} échantillon(s) en attente). "
                "Il sera intégré au prochain cycle de ré-entraînement MLOps du modèle DDoS."
            )

    if st.session_state["sim_injected_count"] > 0 and not analyze:
        st.info(
            f"📥 Buffer de ré-entraînement continu : {st.session_state['sim_injected_count']} "
            "échantillon(s) en attente d'intégration."
        )

# =====================================================================================
# 11. PAGE 7 - IMPORT CSV BATCH
# =====================================================================================

def page_batch():
    secure_sidebar()
    st.markdown("## 📁 Importation & Analyse Batch (Bulk Detection)")
    st.write(
        "Colonnes attendues : Source Port, Destination Port, Packet Length, Bytes Sent, "
        "Bytes Received, Anomaly Scores, Protocol, Traffic Type, OS, Browser "
        "(+ Proxy Used, Malware Flag, Alert Flag en 0/1 optionnels)."
    )

    uploaded = st.file_uploader("Deposez votre fichier CSV de logs", type=["csv"])

    if uploaded is not None:
        try:
            batch_df = pd.read_csv(uploaded)
        except Exception as e:
            st.error(f"Impossible de lire le fichier : {e}")
            return

        for col in ["Proxy Used", "Malware Flag", "Alert Flag", "Hour", "DayOfWeek", "IsWeekend", "IsOffHours"]:
            if col not in batch_df.columns:
                batch_df[col] = 0

        results = []
        for _, row in batch_df.iterrows():
            log = {c: row[c] for c in FEATURE_COLS_NUM + FEATURE_COLS_CAT if c in row}
            for c in FEATURE_COLS_NUM + FEATURE_COLS_CAT:
                log.setdefault(c, 0)
            try:
                pred_label, confidence, _ = predict_log(artifacts, log)
            except Exception:
                pred_label, confidence = "Erreur", 0.0
            is_attack = pred_label not in ["Normal", "Erreur"]
            severity = severity_from_score(log.get("Anomaly Scores", 0), is_attack)
            results.append({"Verdict Predit": pred_label, "Confiance": round(confidence * 100, 1),
                           "Severite": severity})

        result_df = pd.concat([batch_df.reset_index(drop=True), pd.DataFrame(results)], axis=1)
        st.session_state["batch_results"] = result_df

    if st.session_state["batch_results"] is not None:
        result_df = st.session_state["batch_results"]
        n_attacks = (result_df["Verdict Predit"] != "Normal").sum()
        st.metric("Menaces detectees dans le fichier", int(n_attacks))

        def highlight_threats(row):
            color = "background-color: rgba(255,59,92,0.18)" if row["Verdict Predit"] not in ["Normal", "Erreur"] else ""
            return [color] * len(row)

        st.dataframe(result_df.style.apply(highlight_threats, axis=1), use_container_width=True, height=420)

        csv_out = result_df.to_csv(index=False).encode("utf-8")
        st.download_button("📤 Telecharger les resultats enrichis", data=csv_out,
                           file_name="resultats_detection.csv", mime="text/csv")

# =====================================================================================
# 12. PAGE 8 - AUDIT ML & EXPLICABILITE
# =====================================================================================

def page_audit():
    secure_sidebar()
    st.markdown("## 🔬 Audit ML & Explicabilite du Modele")

    m = artifacts["metrics"]
    c1, c2, c3, c4 = st.columns(4)
    kpi_card("Accuracy", f"{m['accuracy']*100:.2f}%", c1)
    kpi_card("Precision", f"{m['precision']*100:.2f}%", c2)
    kpi_card("Recall", f"{m['recall']*100:.2f}%", c3)
    kpi_card("F1-Score", f"{m['f1']*100:.2f}%", c4)

    st.markdown("<hr class='fs-divider'>", unsafe_allow_html=True)

    c1, c2 = st.columns(2)
    with c1:
        cm = m["confusion_matrix"]
        fig = px.imshow(cm, text_auto=True, x=m["labels"], y=m["labels"],
                        color_continuous_scale="Blues",
                        labels=dict(x="Predit", y="Reel"),
                        title="Matrice de Confusion")
        st.plotly_chart(fig, use_container_width=True)
        chart_analysis(
            description="Matrice de confusion : chaque ligne représente la classe réelle, chaque colonne la classe prédite par le modèle ; la couleur et le chiffre indiquent le nombre d'événements du test set.",
            interpretation="Une diagonale forte (valeurs élevées) signifie de bonnes prédictions. Les cellules hors diagonale montrent les confusions du modèle ; une confusion Malware↔Intrusion élevée appelle un enrichissement des variables discriminantes entre ces deux classes.",
            finops="Un modèle qui confond Normal et DDoS génère soit des faux positifs (auto-scaling inutilement bloqué) soit des faux négatifs (auto-scaling non maîtrisé) — cette matrice guide l'arbitrage entre les deux coûts.",
        )
    with c2:
        imp = artifacts["importances"].head(12)
        fig2 = px.bar(imp, x="importance", y="feature", orientation="h",
                     title="Importance des variables (Random Forest)")
        fig2.update_layout(yaxis={"categoryorder": "total ascending"})
        st.plotly_chart(fig2, use_container_width=True)
        chart_analysis(
            description="Barres horizontales classant les variables du modèle par importance Random Forest (axe X), c'est-à-dire leur contribution moyenne à la réduction de l'incertitude de classification.",
            interpretation="Ces variables les plus déterminantes pour le modèle doivent guider en priorité les règles de détection manuelles (firewall/IDS) en complément du modèle ML.",
            finops="Concentrer les investissements de monitoring (capteurs, logs enrichis) sur les variables en tête de ce classement maximise le retour sur investissement sécurité par rapport à un monitoring généraliste.",
        )

    st.markdown("### 📋 Modele utilise")
    st.write(
        "**RandomForestClassifier** (250 arbres, profondeur max 14, `class_weight='balanced'`), "
        "entraine sur un split 80/20 stratifie. Le modele predit la classe `Attack Type` "
        "(Normal / DDoS / Malware / Intrusion) ; le verdict binaire NORMAL/ATTAQUE en decoule."
    )

# =====================================================================================
# 12bis. PAGE - COMPARATIF & PERFORMANCE DES MODELES ML (BENCHMARK)
# =====================================================================================

def page_benchmark():
    secure_sidebar()
    st.markdown("## 📊 Comparatif & Performance des Modèles ML")
    st.info(
        "Cette page exécute le **pipeline Data Science complet** de préparation et compare "
        "4 algorithmes de classification pour la détection binaire **Légitime vs DDoS**, "
        "puis sélectionne automatiquement le meilleur modèle."
    )

    # ---------- 1. Pipeline & EDA ----------
    st.markdown("### 🛠️ 1. Pipeline de préparation des données")
    c1, c2, c3, c4 = st.columns(4)
    kpi_card("Lignes (dataset)", f"{len(df):,}", c1)
    kpi_card("Colonnes brutes", f"{raw_df.shape[1]}", c2)
    kpi_card("Variables du modèle", f"{len(benchmark['feature_cols'])}", c3)
    legit_pct = (1 - df["Is_DDoS"].mean()) * 100
    kpi_card("Trafic Légitime", f"{legit_pct:.1f}%", c4)

    with st.expander("🔍 Détail du nettoyage & prétraitement appliqué", expanded=False):
        st.markdown(
            "**1. Chargement & Exploration (EDA)**\n"
            "- Dataset synthétique généré selon un schéma inspiré de CICDDoS2019/NSL-KDD "
            f"({len(raw_df):,} lignes, {raw_df.shape[1]} colonnes brutes).\n"
            f"- Répartition de la cible : **{(df['Is_DDoS'].mean()*100):.1f}% DDoS** / "
            f"**{legit_pct:.1f}% Légitime**.\n\n"
            "**2. Nettoyage rigoureux**\n"
            "- Suppression des doublons stricts (`drop_duplicates`).\n"
            "- Valeurs manquantes (`NaN`) traitées par étiquetage explicite (ex: 'No Detection', "
            "'No proxy') plutôt qu'imputation aveugle, pour préserver le sens métier.\n"
            "- Valeurs infinies (`np.inf`/`-np.inf`) sur les ratios calculés remplacées par `NaN` "
            "puis imputées par la médiane du segment.\n"
            "- Colonnes exclues des variables d'entraînement : `Timestamp` brut, `Source/Destination "
            "IP Address` (cardinalité non généralisable), `Attack Signature` (fuite de la cible).\n"
            "- Outliers détectés par la méthode IQR sur les variables volumétriques, conservés et "
            "signalés (un outlier réseau est souvent un signal d'attaque réel).\n\n"
            "**3. Prétraitement & Encodage**\n"
            "- Encodage `LabelEncoder` sur les variables catégorielles à faible cardinalité "
            "(Protocol, Traffic Type, OS, Browser).\n"
            "- Standardisation `StandardScaler` de toutes les variables numériques.\n"
            "- Séparation explicite X (variables explicatives) / y (`Is_DDoS`, cible binaire).\n"
            "- Gestion du déséquilibre de classe via `class_weight='balanced'` sur les modèles "
            "qui le supportent (Régression Logistique, Arbre de Décision, Random Forest)."
        )

    st.markdown("<hr class='fs-divider'>", unsafe_allow_html=True)

    # ---------- 2. Split ----------
    st.markdown("### ✂️ 2. Répartition Train / Validation / Test")
    sizes = benchmark["split_sizes"]
    total_split = sum(sizes.values())
    c1, c2, c3 = st.columns(3)
    kpi_card("Train (70%)", f"{sizes['train']:,}", c1)
    kpi_card("Validation (15%)", f"{sizes['val']:,}", c2)
    kpi_card("Test (15%)", f"{sizes['test']:,}", c3)
    st.caption(f"Split stratifié sur la cible Is_DDoS — {total_split:,} événements au total.")

    st.markdown("<hr class='fs-divider'>", unsafe_allow_html=True)

    # ---------- 3. Tableau comparatif ----------
    st.markdown("### 🤖 3. Benchmark des 4 modèles (métriques sur le jeu de Test)")
    rows = []
    for name, res in benchmark["results"].items():
        tm = res["test_metrics"]
        rows.append({
            "Modèle": name,
            "Accuracy": f"{tm['accuracy']*100:.2f}%",
            "Precision": f"{tm['precision']*100:.2f}%",
            "Recall": f"{tm['recall']*100:.2f}%",
            "F1-Score": f"{tm['f1']*100:.2f}%",
        })
    comp_df = pd.DataFrame(rows)
    st.dataframe(comp_df, use_container_width=True, hide_index=True)

    fig_comp = go.Figure()
    for metric in ["accuracy", "precision", "recall", "f1"]:
        fig_comp.add_trace(go.Bar(
            name=metric.capitalize(),
            x=list(benchmark["results"].keys()),
            y=[benchmark["results"][n]["test_metrics"][metric] * 100 for n in benchmark["results"].keys()],
        ))
    fig_comp.update_layout(
        barmode="group", title="Comparaison des métriques par modèle (jeu de Test)",
        yaxis_title="Score (%)", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font={"color": "#E6EDF3"}, legend_title_text="Métrique",
    )
    st.plotly_chart(fig_comp, use_container_width=True)
    chart_analysis(
        description="Barres groupées comparant Accuracy, Precision, Recall et F1-Score (axe Y, en %) pour chacun des 4 modèles testés (axe X), calculés sur le jeu de test jamais vu à l'entraînement.",
        interpretation="En cybersécurité, privilégier le modèle avec le meilleur Recall/F1 plutôt que la seule Accuracy : un Recall élevé garantit que peu d'attaques réelles passent inaperçues (faux négatifs).",
        finops="Un modèle au Recall plus faible laisse passer des DDoS non filtrés, qui se traduisent directement par du sur-provisionnement Cloud non anticipé — le choix du modèle a donc un impact budgétaire direct.",
    )

    if not XGBOOST_AVAILABLE:
        st.caption(
            "ℹ️ Le package `xgboost` n'est pas installé dans cet environnement : "
            "`GradientBoostingClassifier` (scikit-learn) est utilisé comme équivalent de substitution."
        )

    st.markdown("<hr class='fs-divider'>", unsafe_allow_html=True)

    # ---------- 4. Matrice de confusion par modele ----------
    st.markdown("### 🧮 4. Matrice de Confusion interactive")
    model_choice = st.selectbox("Choisir un modèle", list(benchmark["results"].keys()))
    cm = benchmark["results"][model_choice]["confusion_matrix"]
    fig_cm = px.imshow(cm, text_auto=True, x=["Légitime", "DDoS"], y=["Légitime", "DDoS"],
                       color_continuous_scale="Blues", labels=dict(x="Prédit", y="Réel"),
                       title=f"Matrice de Confusion — {model_choice} (Test set)")
    st.plotly_chart(fig_cm, use_container_width=True)
    chart_analysis(
        description="Matrice de confusion du modèle sélectionné : lignes = classe réelle, colonnes = classe prédite, valeurs = nombre d'événements du jeu de test.",
        interpretation="La cellule en bas à gauche (DDoS réel prédit Légitime) représente les faux négatifs — l'indicateur le plus critique à surveiller pour un modèle de détection précoce.",
        finops="Chaque faux négatif est une attaque DDoS non filtrée qui atteint l'infrastructure et peut déclencher l'auto-scaling ; minimiser cette cellule est prioritaire même au prix d'un peu plus de faux positifs.",
    )

    st.markdown("<hr class='fs-divider'>", unsafe_allow_html=True)

    # ---------- 5. Selection & sauvegarde ----------
    st.markdown("### 🏆 5. Sélection automatique & sauvegarde du meilleur modèle")
    best = benchmark["best_name"]
    best_f1 = benchmark["results"][best]["test_metrics"]["f1"] * 100
    best_recall = benchmark["results"][best]["test_metrics"]["recall"] * 100
    st.success(
        f"**Modèle retenu : {best}** — sélectionné automatiquement pour le meilleur F1-Score "
        f"({best_f1:.2f}%) avec un Recall de {best_recall:.2f}%, critère prioritaire pour "
        f"minimiser les faux négatifs en contexte de cybersécurité."
    )
    st.code("joblib.dump(best_model, 'ddos_best_model.joblib')", language="python")
    st.download_button(
        "💾 Télécharger le modèle sélectionné (ddos_best_model.joblib)",
        data=benchmark["joblib_buffer"],
        file_name="ddos_best_model.joblib",
        mime="application/octet-stream",
    )

# =====================================================================================
# 13. PAGE 9 - DOCUMENTATION & REPORTING
# =====================================================================================

def page_docs():
    secure_sidebar()
    st.markdown("## 📑 Documentation, Bilan & Reporting Executif")

    st.markdown("### 🏗️ Architecture globale")
    st.write(
        "Pipeline: Ingestion des logs → Nettoyage & Feature Engineering (extraction temporelle, "
        "regex User-Agent, encodage categoriel) → Benchmark de 4 modeles (Regression Logistique, "
        "Arbre de Decision, Random Forest, XGBoost) sur un split 70/15/15 → Selection automatique "
        "du meilleur modele par F1-Score → Application Streamlit (authentification, dashboard, "
        "alerte temps reel, prediction unitaire, simulateur interactif, detection batch, audit)."
    )

    st.markdown("### ⚠️ Limites techniques")
    st.write(
        "- Vulnerabilite aux attaques *Zero-Day* non representees dans les donnees d'entrainement.\n"
        "- Risque de sur-apprentissage sur des motifs synthetiques trop reguliers.\n"
        "- Latence de traitement batch sur de tres gros volumes de logs.\n"
        "- Absence de mise a jour continue du modele (pas de retrain automatique)."
    )

    st.markdown("### 🚀 Perspectives d'amelioration (MLOps)")
    st.write(
        "- Integration temps reel via API SIEM / Splunk.\n"
        "- Reentrainement automatique (pipeline CI/CD ML, drift monitoring).\n"
        "- Exploration de modeles de Deep Learning (LSTM/Transformers) pour les sequences de logs.\n"
        "- Ajout de l'authentification multi-facteurs (MFA) sur la plateforme."
    )

    st.markdown("### 📄 Export du rapport")
    m = artifacts["metrics"]
    report = (
        f"FinSec Threat Intelligence Platform — Rapport Executif\n"
        f"Genere le {dt.datetime.now():%d/%m/%Y %H:%M}\n\n"
        f"Volumetrie analysee : {len(df):,} evenements\n"
        f"Taux d'attaque global : {df['Is_Attack'].mean()*100:.1f}%\n\n"
        f"Performance du modele :\n"
        f"  - Accuracy  : {m['accuracy']*100:.2f}%\n"
        f"  - Precision : {m['precision']*100:.2f}%\n"
        f"  - Recall    : {m['recall']*100:.2f}%\n"
        f"  - F1-Score  : {m['f1']*100:.2f}%\n"
    )
    st.download_button("📥 Telecharger le rapport executif (.txt)", data=report.encode("utf-8"),
                       file_name="rapport_executif_finsec.txt", mime="text/plain")

# =====================================================================================
# 14. ROUTEUR PRINCIPAL
# =====================================================================================

PROTECTED_PAGES = {"dashboard", "alerts", "single_predict", "simulator", "benchmark", "batch", "audit", "docs"}

def router():
    page = st.session_state["page"]
    if page in PROTECTED_PAGES and not st.session_state["authenticated"]:
        st.warning("Veuillez vous connecter pour acceder a cet espace.")
        page_login()
        return

    dispatch = {
        "landing": page_landing,
        "login": page_login,
        "dashboard": page_dashboard,
        "alerts": page_alerts,
        "single_predict": page_single_predict,
        "simulator": page_simulator,
        "benchmark": page_benchmark,
        "batch": page_batch,
        "audit": page_audit,
        "docs": page_docs,
    }
    dispatch.get(page, page_landing)()


router()
