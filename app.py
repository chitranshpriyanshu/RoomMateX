import hashlib
import io
import os
import random
import streamlit as st
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
import networkx as nx
import seaborn as sns
import matplotlib.pyplot as plt

from src.data.feature_engine import NUMERIC_COLS, HOBBY_COLS, pair_score
from src.graph.graph_builder import build_edges
from src.graph.matcher import max_weight_matching
from src.utils.email_sender import send_email

# ---------------- PAGE CONFIG (must be first Streamlit call) ----------------
st.set_page_config(page_title="RoomMateX Dashboard", layout="wide")


# ---------------- SECRETS HELPER ----------------
def get_secret(key, default=None):
    try:
        if key in st.secrets:
            return st.secrets[key]
    except Exception:
        pass
    return os.environ.get(key, default)


# ---------------- LOGIN CONFIG ----------------
USERNAME = get_secret("APP_USER", "admin")
PASSWORD = get_secret("APP_PASS", "roommatex123")

if "logged_in" not in st.session_state:
    st.session_state.logged_in = False

# ---------------- LOGIN PAGE ----------------
if not st.session_state.logged_in:
    st.title("RoomMateX Login")

    username = st.text_input("Username")
    password = st.text_input("Password", type="password")

    if st.button("Login"):
        if username == USERNAME and password == PASSWORD:
            st.session_state.logged_in = True
            st.rerun()
        else:
            st.error("Invalid credentials")

    st.stop()

# ---------------- HEADER ----------------
col_title, col_logout = st.columns([8, 1])
with col_title:
    st.title("RoomMateX Roommate Matching System")
with col_logout:
    if st.button("Logout"):
        st.session_state.logged_in = False
        st.rerun()

# ---------------- DATA ----------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "data", "processed", "cleaned_data.csv")
REQUIRED_COLS = ["name", "Email", "gender"] + NUMERIC_COLS + HOBBY_COLS

st.sidebar.header("Dataset")
uploaded_file = st.sidebar.file_uploader(
    "Upload cleaned CSV",
    type=["csv"],
    help="Upload cleaned_data.csv to run matching without storing student data in GitHub.",
)

if uploaded_file is not None:
    raw_bytes = uploaded_file.getvalue()
    try:
        df = pd.read_csv(io.BytesIO(raw_bytes)).reset_index(drop=True)
    except Exception as exc:
        st.error(f"Failed to read uploaded CSV: {exc}")
        st.stop()
    data_source_id = ("upload", hashlib.sha256(raw_bytes).hexdigest())
    st.sidebar.success(f"Loaded `{uploaded_file.name}` ({len(df)} rows)")
elif os.path.exists(DATA_PATH):
    df = pd.read_csv(DATA_PATH).reset_index(drop=True)
    data_source_id = ("local", DATA_PATH, os.path.getmtime(DATA_PATH))
    st.sidebar.caption(f"Using local `cleaned_data.csv` ({len(df)} rows)")
else:
    st.info("No dataset loaded. Upload `cleaned_data.csv` in the sidebar to get started.")
    st.stop()

if df.empty:
    st.error("The loaded dataset is empty.")
    st.stop()

missing_cols = [col for col in REQUIRED_COLS if col not in df.columns]
if missing_cols:
    st.error(f"Dataset is missing required columns: {', '.join(missing_cols)}")
    st.stop()

if st.session_state.get("data_source_id") != data_source_id:
    st.session_state.data_source_id = data_source_id
    st.session_state.match_state = None

# ---------------- SIDEBAR ----------------
st.sidebar.header("Parameters")
lambda_ = st.sidebar.slider("Lambda (Conflict Penalty)", 0.1, 2.0, 1.2, 0.1)
threshold = st.sidebar.slider("Conflict Threshold", 0.1, 1.0, 0.4, 0.05)


# ---------------- FUNCTIONS ----------------
def explain_pair(a, b):
    reasons = []
    row_a = df.loc[a]
    row_b = df.loc[b]

    if abs(row_a['sleep_time_norm'] - row_b['sleep_time_norm']) < 0.2:
        reasons.append("Similar sleep schedule")

    if abs(row_a['cleanliness_norm'] - row_b['cleanliness_norm']) < 0.2:
        reasons.append("Similar cleanliness")

    if abs(row_a['social_norm'] - row_b['social_norm']) < 0.2:
        reasons.append("Similar social behavior")

    common_hobbies = [
        col.replace("hobby_", "").capitalize()
        for col in HOBBY_COLS
        if col in df.columns and int(row_a[col]) == 1 and int(row_b[col]) == 1
    ]
    if common_hobbies:
        reasons.append(f"Common hobbies: {', '.join(common_hobbies)}")

    snore_clash = (
        row_a['snore_freq_norm'] * row_b['snore_sensitivity_norm']
        + row_b['snore_freq_norm'] * row_a['snore_sensitivity_norm']
    ) / 2.0
    if snore_clash < 0.25:
        reasons.append("Low snoring conflict")

    noise_clash = (
        row_a['friends_freq_norm'] * (1.0 - row_b['noise_tolerance_norm'])
        + row_b['friends_freq_norm'] * (1.0 - row_a['noise_tolerance_norm'])
    ) / 2.0
    if noise_clash < 0.25:
        reasons.append("Compatible noise tolerance")

    return reasons


def compatibility_metrics(a, b, penalty_lambda):
    score, cs, cf = pair_score(df.loc[a], df.loc[b], lambda_=penalty_lambda)
    sleep = 1.0 - abs(float(df.loc[a, 'sleep_time_norm']) - float(df.loc[b, 'sleep_time_norm']))
    clean = 1.0 - abs(float(df.loc[a, 'cleanliness_norm']) - float(df.loc[b, 'cleanliness_norm']))
    social = 1.0 - abs(float(df.loc[a, 'social_norm']) - float(df.loc[b, 'social_norm']))
    return score, cs, cf, sleep, clean, social


def average_score(pairs, penalty_lambda):
    if not pairs:
        return 0.0
    return sum(pair_score(df.loc[a], df.loc[b], lambda_=penalty_lambda)[0] for a, b in pairs) / len(pairs)


def greedy_pair(nodes, penalty_lambda):
    """Same-gender greedy baseline matching. Returns (pairs, leftover_nodes)."""
    pairs = []
    leftover = []

    by_gender = {}
    for idx in nodes:
        g = df.loc[idx, 'gender']
        by_gender.setdefault(g, []).append(idx)

    for group_nodes in by_gender.values():
        used = set()
        for i in group_nodes:
            if i in used:
                continue

            best_j = None
            best_score = float("-inf")
            for j in group_nodes:
                if j != i and j not in used:
                    score = pair_score(df.loc[i], df.loc[j], lambda_=penalty_lambda)[0]
                    if score > best_score:
                        best_score = score
                        best_j = j

            if best_j is not None:
                pairs.append((i, best_j))
                used.add(i)
                used.add(best_j)
            else:
                leftover.append(i)

    return pairs, leftover


# ---------------- SESSION ----------------
if "match_state" not in st.session_state:
    st.session_state.match_state = None

# ---------------- RUN ----------------
if st.button("Run RoomMateX Matching"):
    edges = build_edges(df, lambda_=lambda_, threshold=threshold)
    blossom_pairs = list(max_weight_matching(edges))

    matched_nodes = {n for pair in blossom_pairs for n in pair}
    unmatched = [i for i in df.index if i not in matched_nodes]
    fallback_pairs, leftover = greedy_pair(unmatched, penalty_lambda=lambda_)

    final_pairs = blossom_pairs + fallback_pairs
    blossom_set = {frozenset(p) for p in blossom_pairs}

    room_numbers = list(range(100, 100 + len(final_pairs)))
    random.shuffle(room_numbers)
    pair_with_rooms = [
        (a, b, room_numbers[i], "RoomMateX" if frozenset((a, b)) in blossom_set else "Fallback")
        for i, (a, b) in enumerate(final_pairs)
    ]

    greedy_baseline_pairs, _ = greedy_pair(list(df.index), penalty_lambda=lambda_)
    greedy_score = average_score(greedy_baseline_pairs, penalty_lambda=lambda_)
    roommatex_score = average_score(final_pairs, penalty_lambda=lambda_)

    st.session_state.match_state = {
        "final_pairs": final_pairs,
        "pair_with_rooms": pair_with_rooms,
        "leftover": leftover,
        "lambda": lambda_,
        "threshold": threshold,
        "greedy_score": greedy_score,
        "roommatex_score": roommatex_score,
    }

# ---------------- STOP IF NOT RUN ----------------
if st.session_state.match_state is None:
    st.warning("Run matching first.")
    st.stop()

state = st.session_state.match_state
final_pairs = state["final_pairs"]
pair_with_rooms = state["pair_with_rooms"]
leftover = state["leftover"]
run_lambda = state["lambda"]
run_threshold = state["threshold"]
greedy_score = state["greedy_score"]
roommatex_score = state["roommatex_score"]

if run_lambda != lambda_ or run_threshold != threshold:
    st.info(
        f"Showing results from lambda={run_lambda}, threshold={run_threshold}. "
        "Click 'Run RoomMateX Matching' to re-run with updated sliders."
    )

# ---------------- METRICS ----------------
col1, col2, col3, col4 = st.columns(4)
col1.metric("Students", len(df))
col2.metric("Pairs Formed", len(final_pairs))
col3.metric("Unmatched", len(leftover))
col4.metric("Avg Score", f"{roommatex_score:.3f}")

# ---------------- COMPARISON ----------------
st.subheader("Algorithm Comparison (Same Parameters)")
colA, colB, colC = st.columns(3)
colA.metric("Greedy Baseline", f"{greedy_score:.3f}")
colB.metric("RoomMateX (Blossom)", f"{roommatex_score:.3f}")

delta = roommatex_score - greedy_score
if abs(greedy_score) > 1e-9:
    pct = (delta / abs(greedy_score)) * 100
    colC.metric("Delta", f"{delta:+.3f}", f"{pct:+.2f}%")
else:
    colC.metric("Delta", f"{delta:+.3f}")

# ---------------- CSV EXPORT ----------------
st.subheader("Export")
csv_data = []
for a, b, room, method in pair_with_rooms:
    score, cs, cf, _, _, _ = compatibility_metrics(a, b, run_lambda)
    csv_data.append({
        "Room": room,
        "Student 1": df.loc[a, 'name'],
        "Student 2": df.loc[b, 'name'],
        "Gender": df.loc[a, 'gender'],
        "Method": method,
        "Score": round(score, 3),
        "Similarity": round(cs, 3),
        "Conflict": round(cf, 3),
    })

st.download_button(
    "Download CSV",
    pd.DataFrame(csv_data).to_csv(index=False),
    "pairs.csv",
    mime="text/csv",
)

# ---------------- HEATMAP ----------------
st.subheader("Compatibility Heatmap")
n = len(df)
matrix = [[0.0] * n for _ in range(n)]
indices = list(df.index)
for pos_i, i in enumerate(indices):
    matrix[pos_i][pos_i] = 1.0
    for pos_j in range(pos_i + 1, n):
        j = indices[pos_j]
        val = pair_score(df.loc[i], df.loc[j], lambda_=run_lambda)[0]
        matrix[pos_i][pos_j] = val
        matrix[pos_j][pos_i] = val

fig, ax = plt.subplots(figsize=(8, 6))
sns.heatmap(matrix, ax=ax, cmap="viridis")
st.pyplot(fig)
plt.close(fig)

# ---------------- DISTRIBUTION ----------------
st.subheader("Score Distribution")
scores = [pair_score(df.loc[a], df.loc[b], lambda_=run_lambda)[0] for a, b in final_pairs]
if scores:
    st.plotly_chart(px.histogram(x=scores, labels={"x": "Pair Score", "y": "Count"}), use_container_width=True)

# ---------------- MATCHES ----------------
st.subheader("Roommate Pairs")
email_user = get_secret("EMAIL_USER")
email_pass = get_secret("EMAIL_PASS")

for a, b, room, method in pair_with_rooms:
    name_a = df.loc[a, 'name']
    name_b = df.loc[b, 'name']
    email_a = df.loc[a, 'Email']
    email_b = df.loc[b, 'Email']

    score, cs, cf, sleep, clean, social = compatibility_metrics(a, b, run_lambda)
    reasons = explain_pair(a, b)

    with st.container(border=True):
        col_info, col_btn = st.columns([4, 1])
        with col_info:
            st.markdown(f"**{name_a} ↔ {name_b}**  ·  Room `{room}`  ·  `{method}`")
            st.caption(f"Score: {score:.3f} | Similarity: {cs:.3f} | Conflict: {cf:.3f}")
        with col_btn:
            if st.button("Send Email", key=f"email_{a}_{b}"):
                body_a = (
                    f"Hey {name_a}! You are paired with {name_b} in Room {room}.\n"
                    "We hope you both will have a great experience together.\n"
                    "This is a system generated email. Thank you for your participation!"
                )
                body_b = (
                    f"Hey {name_b}! You are paired with {name_a} in Room {room}.\n"
                    "We hope you both will have a great experience together.\n"
                    "This is a system generated email. Thank you for your participation!"
                )
                res_a = send_email(email_a, "Roommate Assigned", body_a, sender=email_user, password=email_pass)
                res_b = send_email(email_b, "Roommate Assigned", body_b, sender=email_user, password=email_pass)

                if res_a is True and res_b is True:
                    st.success("Emails sent")
                else:
                    st.error(f"Email failed: {res_a if res_a is not True else res_b}")

        with st.expander("Details"):
            st.write(f"Emails: {email_a}, {email_b}")
            st.write(f"Sleep similarity: {sleep:.2f} | Cleanliness similarity: {clean:.2f} | Social similarity: {social:.2f}")
            if reasons:
                st.write("Highlights: " + ", ".join(reasons))
            else:
                st.write("No strong shared highlights (fallback / constrained pairing).")

if leftover:
    st.subheader("Unmatched Students")
    for idx in leftover:
        st.write(f"- {df.loc[idx, 'name']} ({df.loc[idx, 'gender']})")

# ---------------- GRAPH ----------------
st.subheader("Matching Graph")
if len(df) > 0:
    G = nx.Graph()
    for i in df.index:
        G.add_node(i)
    for a, b in final_pairs:
        G.add_edge(a, b)

    pos = nx.spring_layout(G, seed=42)

    edge_x, edge_y = [], []
    for a, b in final_pairs:
        x0, y0 = pos[a]
        x1, y1 = pos[b]
        edge_x.extend([x0, x1, None])
        edge_y.extend([y0, y1, None])

    edge_trace = go.Scatter(
        x=edge_x, y=edge_y, mode='lines', hoverinfo='none', name='Pairs'
    )

    node_x, node_y, node_text = zip(*[
        (pos[n][0], pos[n][1], f"{df.loc[n, 'name']} ({df.loc[n, 'gender']})")
        for n in df.index
    ])
    node_trace = go.Scatter(
        x=node_x, y=node_y, mode='markers', text=node_text, hoverinfo='text', name='Students'
    )

    fig_graph = go.Figure(data=[edge_trace, node_trace])
    fig_graph.update_layout(showlegend=False, xaxis=dict(visible=False), yaxis=dict(visible=False))
    st.plotly_chart(fig_graph, use_container_width=True)
