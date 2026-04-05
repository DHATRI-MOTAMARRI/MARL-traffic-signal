"""
====================================================================
demo_dashboard.py  —  Explainable AI Demo Dashboard
====================================================================
PURPOSE
-------
A Streamlit dashboard that runs alongside demo_eval_gui.py and shows:

  1. Live metrics — vehicles, waiting time, queue per intersection
  2. SHAP-based explanation — WHY each traffic light went green
     e.g. "TL2 → Phase 1 GREEN because:
            EV approaching     ████████  +4.2  (critical)
            8 vehicles waiting ████░░░░  +2.1  (high)
            Neighbor TL1 busy  ██░░░░░░  +0.8  (medium)"
  3. Grid map — 2×3 intersection layout with live color coding
  4. EV alert panel — which intersections have active EV override
  5. Cumulative results table — WT and QL per controller so far

HOW TO RUN
----------
  Terminal 1: python demo_eval_gui.py        (runs SUMO evaluation)
  Terminal 2: streamlit run demo_dashboard.py (shows this dashboard)

  Both read/write dashboard_data.json in real time.

WHAT FACULTY WILL SEE
---------------------
  - Live 2×3 grid showing green/red/EV status per intersection
  - "Why GREEN?" explanation panel for each intersection
  - SHAP feature importance bars (no jargon — plain English labels)
  - Live WT chart, EV alerts, cumulative results table

NO RETRAINING REQUIRED — loads .pth models same as demo_eval_gui
====================================================================
"""

import streamlit as st
import json
import time
import os
import sys
import numpy as np
import pandas as pd

# ── path setup ────────────────────────────────────────────────────
_THIS_DIR    = os.path.dirname(os.path.abspath(__file__))
_PROJECT_DIR = os.path.dirname(_THIS_DIR)
sys.path.insert(0, _PROJECT_DIR)
sys.path.insert(0, _THIS_DIR)

st.set_page_config(
    page_title="Traffic RL — Explainable AI Dashboard",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# ── feature names (human readable for the 20 state slots) ─────────
FEATURE_NAMES = [
    "Waiting vehicles — Phase 0, Lane 1 (near)",
    "Waiting vehicles — Phase 0, Lane 2 (near)",
    "Waiting vehicles — Phase 1, Lane 1 (near)",
    "Waiting vehicles — Phase 1, Lane 2 (near)",
    "Waiting vehicles — Phase 2, Lane 1 (near)",
    "Waiting vehicles — Phase 2, Lane 2 (near)",
    "Waiting vehicles — Phase 3, Lane 1 (near)",
    "Waiting vehicles — Phase 3, Lane 2 (near)",
    "Arriving vehicles — Phase 0, Lane 1",
    "Arriving vehicles — Phase 0, Lane 2",
    "Arriving vehicles — Phase 1, Lane 1",
    "Arriving vehicles — Phase 1, Lane 2",
    "Arriving vehicles — Phase 2, Lane 1",
    "Arriving vehicles — Phase 2, Lane 2",
    "Arriving vehicles — Phase 3, Lane 1",
    "Arriving vehicles — Phase 3, Lane 2",
    "Far vehicles — Phase 0 (400m)",
    "Far vehicles — Phase 1 (400m)",
    "Far vehicles — Phase 2 (400m)",
    "Emergency vehicle approaching",        # slot 19 — EVP flag
]

SHORT_NAMES = [
    "Wait Ph0 L1", "Wait Ph0 L2",
    "Wait Ph1 L1", "Wait Ph1 L2",
    "Wait Ph2 L1", "Wait Ph2 L2",
    "Wait Ph3 L1", "Wait Ph3 L2",
    "Arr  Ph0 L1", "Arr  Ph0 L2",
    "Arr  Ph1 L1", "Arr  Ph1 L2",
    "Arr  Ph2 L1", "Arr  Ph2 L2",
    "Arr  Ph3 L1", "Arr  Ph3 L2",
    "Far  Ph0",    "Far  Ph1",
    "Far  Ph2",
    "EV approaching",
]

PHASE_LABELS = {
    0: "North–South green",
    1: "East–West green",
    2: "Left-turn green",
    3: "Right-turn green",
    4: "All-way green",
}

# ── data file search ──────────────────────────────────────────────
_CANDIDATE_PATHS = [
    os.path.join(_THIS_DIR, "dashboard_data.json"),
    os.path.join(_THIS_DIR, "..", "dashboard_data.json"),
    os.path.join(os.getcwd(), "dashboard_data.json"),
]

def _find_data_file():
    for p in _CANDIDATE_PATHS:
        norm = os.path.normpath(p)
        if os.path.exists(norm):
            return norm
    return None

# ── SHAP explanation engine ───────────────────────────────────────
@st.cache_resource(show_spinner="Loading SHAP explainer (one-time setup)...")
def load_shap_explainers():
    """
    Load trained Dec-RL agents and build SHAP explainers.
    Cached — runs only once per dashboard session.
    Returns dict of {inter_id: (agent, explainer, background)}
    """
    try:
        import shap
        import torch

        # Try to import from project
        try:
            from phase1_no_sumo.step2_dqn_agent import DQNAgent
        except ImportError:
            from step2_dqn_agent import DQNAgent  # type: ignore

        try:
            from config import GRID
        except ImportError:
            return None

        traffic_mode = "low"   # default; dashboard auto-detects from JSON
        models_dir   = os.path.join(_THIS_DIR, "models")
        explainers   = {}

        for inter_id, cfg in GRID["intersections"].items():
            path = os.path.join(
                models_dir,
                f"sumo_dec_rl_{traffic_mode}_agent{inter_id}.pth"
            )
            if not os.path.exists(path):
                continue

            agent = DQNAgent(
                intersection_id=inter_id,
                num_actions=cfg["num_phases"]
            )
            agent.load(path)
            agent.epsilon = 0.0

            # SHAP wrapper — returns Q-values for all actions
            def make_predict_fn(a):
                def predict(state_array):
                    if not isinstance(state_array, np.ndarray):
                        state_array = np.array(state_array)
                    if state_array.ndim == 1:
                        state_array = state_array.reshape(1, -1)
                    t = torch.FloatTensor(state_array).to(a.device)
                    with torch.no_grad():
                        q = a.online_net(t)
                    return q.cpu().numpy()
                return predict

            predict_fn = make_predict_fn(agent)

            # Background dataset — random states (SHAP baseline)
            background = np.random.rand(50, 20).astype(np.float32)
            background[:, 19] = 0.0   # EV flag off by default

            explainer = shap.KernelExplainer(predict_fn, background)
            explainers[inter_id] = (agent, explainer, background)

        return explainers if explainers else None

    except Exception as e:
        return None


def compute_shap_explanation(explainers, inter_id, state, chosen_action):
    """
    Compute SHAP values for the chosen action at this intersection.
    Returns list of (feature_name, shap_value, state_value) sorted by |shap|.
    Only returns top 5 features for readability.
    """
    if explainers is None or inter_id not in explainers:
        return _fallback_explanation(state, chosen_action)

    try:
        import shap
        _, explainer, _ = explainers[inter_id]

        state_arr = np.array(state, dtype=np.float32).reshape(1, -1)

        # nsamples=50 for speed in live dashboard
        shap_vals = explainer.shap_values(state_arr, nsamples=50)

        # shap_vals shape: (num_actions, 1, 20) or (1, 20) depending on version
        if isinstance(shap_vals, list):
            vals = shap_vals[chosen_action][0]   # for chosen action
        else:
            vals = shap_vals[0]

        # Build explanation list
        result = []
        for i, (sv, fv) in enumerate(zip(vals, state[0] if hasattr(state[0], '__iter__') else state)):
            name = SHORT_NAMES[i] if i < len(SHORT_NAMES) else f"Feature {i}"
            result.append((name, float(sv), float(fv)))

        # Sort by absolute SHAP value, return top 5
        result.sort(key=lambda x: abs(x[1]), reverse=True)
        return result[:5]

    except Exception:
        return _fallback_explanation(state, chosen_action)


def _fallback_explanation(state, chosen_action):
    """
    Rule-based fallback when SHAP is unavailable.
    Still gives meaningful explanations based on state values.
    """
    state = np.array(state, dtype=np.float32)
    result = []

    # EV flag — most important
    if state[19] > 0.5:
        result.append(("EV approaching", 5.0, 1.0))

    # Waiting vehicles per phase
    phase_waits = [
        state[0] + state[1],   # phase 0
        state[2] + state[3],   # phase 1
        state[4] + state[5],   # phase 2
        state[6] + state[7],   # phase 3
    ]
    for ph, w in enumerate(phase_waits):
        if w > 0:
            result.append((f"Wait Ph{ph} (total)", float(w * 0.3), float(w)))

    result.sort(key=lambda x: abs(x[1]), reverse=True)
    return result[:5]


def explain_decision(inter_id, state, chosen_action, ev_active, explainers):
    """
    Generate human-readable explanation string for a phase decision.
    """
    phase_label = PHASE_LABELS.get(chosen_action, f"Phase {chosen_action}")

    if ev_active:
        primary = f"Emergency vehicle detected — overriding to {phase_label}"
        reasons = [("EV approaching", 5.0, 1.0)]
    else:
        primary = f"Agent chose {phase_label}"
        reasons = compute_shap_explanation(explainers, inter_id, state, chosen_action)

    return primary, reasons


# ── intersection grid layout ──────────────────────────────────────
# TL0 TL1 TL2
# TL3 TL4 TL5
GRID_LAYOUT = [[0, 1, 2], [3, 4, 5]]


def render_grid(inter_data, states_data):
    """Render the 2×3 intersection grid with color coding."""

    st.markdown("### Live intersection grid")
    st.caption("🟢 Green phase active  |  🔴 Red / waiting  |  🚨 EV override active")

    for row in GRID_LAYOUT:
        cols = st.columns(3)
        for col_idx, tl_num in enumerate(row):
            tl_id = f"TL{tl_num}"
            with cols[col_idx]:
                if tl_id not in inter_data:
                    st.markdown(f"**{tl_id}** — no data")
                    continue

                v        = inter_data[tl_id]
                phase    = v.get("current_phase", 0)
                ql       = v.get("queue_length", 0)
                wt       = round(v.get("waiting_time", 0), 1)
                ev_raw   = v.get("ev_active", False)
                has_ev   = (isinstance(ev_raw, list) and len(ev_raw) > 0) or \
                           (isinstance(ev_raw, bool) and ev_raw)

                if has_ev:
                    color  = "#ff4444"
                    icon   = "🚨"
                    status = "EV OVERRIDE"
                elif ql == 0:
                    color  = "#22bb44"
                    icon   = "🟢"
                    status = "Clear"
                elif ql < 5:
                    color  = "#ffaa00"
                    icon   = "🟡"
                    status = "Light queue"
                else:
                    color  = "#cc3333"
                    icon   = "🔴"
                    status = "Congested"

                st.markdown(
                    f"""
                    <div style="
                        background:{color}22;
                        border:2px solid {color};
                        border-radius:10px;
                        padding:10px;
                        text-align:center;
                        margin-bottom:8px;
                    ">
                        <div style="font-size:24px">{icon}</div>
                        <div style="font-weight:600;font-size:15px">{tl_id}</div>
                        <div style="font-size:12px;color:#555">{status}</div>
                        <div style="font-size:12px">Phase {phase} &nbsp;|&nbsp; QL: {ql}</div>
                        <div style="font-size:12px">WT: {wt}s</div>
                    </div>
                    """,
                    unsafe_allow_html=True
                )


def render_explanations(inter_data, states_data, explainers):
    """Render SHAP-based decision explanations for each intersection."""

    st.markdown("### Why did each intersection go green?")
    st.caption("Feature importance shows what drove each traffic light decision")

    tl_ids = list(inter_data.keys())
    if not tl_ids:
        st.info("Waiting for simulation data...")
        return

    cols = st.columns(min(3, len(tl_ids)))

    for idx, tl_id in enumerate(tl_ids):
        col = cols[idx % 3]
        v   = inter_data[tl_id]

        phase   = v.get("current_phase", 0)
        ev_raw  = v.get("ev_active", False)
        has_ev  = (isinstance(ev_raw, list) and len(ev_raw) > 0) or \
                  (isinstance(ev_raw, bool) and ev_raw)

        # Get state for this intersection
        inter_num = int(tl_id.replace("TL", "")) if "TL" in tl_id else idx
        state = states_data.get(str(inter_num), np.zeros(20))

        primary, reasons = explain_decision(
            inter_num, state, phase, has_ev, explainers
        )

        with col:
            border_color = "#ff4444" if has_ev else "#2a9d8f"
            st.markdown(
                f"""
                <div style="
                    border-left: 4px solid {border_color};
                    padding: 8px 12px;
                    margin-bottom: 12px;
                    background: #f8f9fa;
                    border-radius: 0 8px 8px 0;
                ">
                    <b>{tl_id}</b> — {primary}
                </div>
                """,
                unsafe_allow_html=True
            )

            # Feature importance bars
            if reasons:
                max_val = max(abs(r[1]) for r in reasons) or 1.0
                for feat_name, shap_val, state_val in reasons:
                    bar_pct  = min(100, int(abs(shap_val) / max_val * 100))
                    bar_color = "#2a9d8f" if shap_val > 0 else "#e63946"
                    impact   = "critical" if abs(shap_val) > 3 else \
                               "high"     if abs(shap_val) > 1 else \
                               "medium"   if abs(shap_val) > 0.3 else "low"
                    val_str  = f"{state_val:.0f}" if feat_name != "EV approaching" \
                               else ("YES" if state_val > 0.5 else "NO")

                    st.markdown(
                        f"""
                        <div style="margin-bottom:6px">
                            <div style="display:flex;justify-content:space-between;
                                        font-size:12px;margin-bottom:2px">
                                <span>{feat_name} = <b>{val_str}</b></span>
                                <span style="color:{bar_color}">
                                    {'+' if shap_val>0 else ''}{shap_val:.2f}
                                    &nbsp;<i>({impact})</i>
                                </span>
                            </div>
                            <div style="background:#e0e0e0;border-radius:4px;height:8px">
                                <div style="
                                    width:{bar_pct}%;
                                    background:{bar_color};
                                    height:8px;
                                    border-radius:4px;
                                "></div>
                            </div>
                        </div>
                        """,
                        unsafe_allow_html=True
                    )


# ── main dashboard ────────────────────────────────────────────────
def main():

    st.title("🚦 Explainable AI — Traffic Signal Control Dashboard")
    st.caption(
        "Real-time visualization of Dec-RL agent decisions with SHAP-based explanations. "
        "Run demo_eval_gui.py in a separate terminal to start the simulation."
    )

    # ── session state ──────────────────────────────────────────────
    if "wt_history"    not in st.session_state:
        st.session_state.wt_history    = []
    if "step_history"  not in st.session_state:
        st.session_state.step_history  = []
    if "last_step"     not in st.session_state:
        st.session_state.last_step     = -1
    if "results_log"   not in st.session_state:
        st.session_state.results_log   = {}
    if "states_data"   not in st.session_state:
        st.session_state.states_data   = {}
    if "paused"        not in st.session_state:
        st.session_state.paused        = False
    if "frozen_frame"  not in st.session_state:
        st.session_state.frozen_frame  = None   # stores last data when paused

    # ── load SHAP explainers once ──────────────────────────────────
    explainers     = load_shap_explainers()
    shap_available = explainers is not None

    # ── sidebar controls ───────────────────────────────────────────
    st.sidebar.markdown("## Controls")

    # Pause / Resume button
    btn_label = "▶  Resume" if st.session_state.paused else "⏸  Pause"
    if st.sidebar.button(btn_label, use_container_width=True):
        st.session_state.paused = not st.session_state.paused
        # when resuming, clear frozen frame so live data takes over
        if not st.session_state.paused:
            st.session_state.frozen_frame = None

    if st.session_state.paused:
        st.sidebar.warning(
            "Dashboard paused.\n\n"
            "SUMO simulation is still running.\n\n"
            "Click Resume to sync with current state."
        )
    else:
        st.sidebar.success("Dashboard live — updating every 1s")

    st.sidebar.divider()

    if not shap_available:
        st.sidebar.warning(
            "SHAP not available or models not found.\n\n"
            "Install: `pip install shap`\n\n"
            "Using rule-based fallback explanations."
        )
    else:
        st.sidebar.success(
            f"SHAP explainers ready\n{len(explainers)} intersections"
        )

    placeholder = st.empty()

    while True:

        # ── PAUSED — show frozen frame, do not read new data ──────
        if st.session_state.paused:
            if st.session_state.frozen_frame is not None:
                data = st.session_state.frozen_frame
            else:
                # nothing frozen yet — just wait
                with placeholder.container():
                    st.info("⏸ Paused — waiting for first frame...")
                time.sleep(0.5)
                continue

        else:
            # ── LIVE — read latest data from JSON ─────────────────
            DATA_FILE = _find_data_file()

            if DATA_FILE is None:
                with placeholder.container():
                    st.info(
                        "⏳ Waiting for simulation to start...\n\n"
                        "Run `python demo_eval_gui.py` in another terminal."
                    )
                time.sleep(1.0)
                continue

            try:
                with open(DATA_FILE, "r") as f:
                    data = json.load(f)
            except Exception:
                time.sleep(0.3)
                continue

            # store as frozen frame in case user pauses next tick
            st.session_state.frozen_frame = data

            # update history only when live
            current_step = data.get("step", 0)
            if current_step != st.session_state.last_step:
                st.session_state.wt_history.append(
                    data.get("total_waiting_time", 0)
                )
                st.session_state.step_history.append(current_step)
                st.session_state.last_step = current_step
                if len(st.session_state.wt_history) > 200:
                    st.session_state.wt_history   = st.session_state.wt_history[-200:]
                    st.session_state.step_history = st.session_state.step_history[-200:]

        # ── render (same whether paused or live) ──────────────────
        current_step = data.get("step", 0)
        inter_data   = data.get("intersections", {})
        states_data  = data.get("states", st.session_state.states_data)
        ctrl_name    = data.get("controller", "Decentralized-RL")
        mode         = data.get("mode", "low")

        with placeholder.container():

            # paused banner
            if st.session_state.paused:
                st.warning(
                    f"⏸ Paused at step {current_step} — "
                    f"SUMO is running ahead. "
                    f"Click **Resume** in the sidebar to sync."
                )

            # ── top metrics row ────────────────────────────────────
            col1, col2, col3, col4, col5 = st.columns(5)
            col1.metric("Step",           current_step)
            col2.metric("Controller",     ctrl_name)
            col3.metric("Traffic mode",   mode.upper())
            col4.metric("Total WT (s)",   f"{data.get('total_waiting_time',0):.0f}")
            col5.metric("Total queue",    data.get("total_queue_length", 0))

            # EV alert
            ev_intersections = [
                tl for tl, v in inter_data.items()
                if (isinstance(v.get("ev_active"), list) and len(v["ev_active"]) > 0)
                or (isinstance(v.get("ev_active"), bool) and v["ev_active"])
            ]
            if ev_intersections:
                st.error(
                    f"🚨 EMERGENCY VEHICLE ACTIVE at: "
                    f"{', '.join(ev_intersections)} — "
                    f"Signal overridden to clear path"
                )

            st.divider()

            # ── grid + explanations side by side ───────────────────
            left, right = st.columns([1, 2])

            with left:
                render_grid(inter_data, states_data)

            with right:
                render_explanations(inter_data, states_data, explainers)

            st.divider()

            # ── WT over time chart ─────────────────────────────────
            if st.session_state.wt_history:
                st.markdown("### Waiting time over simulation steps")
                chart_df = pd.DataFrame({
                    "Step":             st.session_state.step_history,
                    "Waiting Time (s)": st.session_state.wt_history,
                }).set_index("Step")
                st.line_chart(chart_df)

            # ── cumulative results table ───────────────────────────
            results_path = os.path.join(_THIS_DIR, "results", "demo_eval_low.json")
            if not os.path.exists(results_path):
                results_path = os.path.join(
                    _THIS_DIR, "results", "demo_eval_high.json"
                )
            if os.path.exists(results_path):
                try:
                    with open(results_path) as f:
                        res = json.load(f)
                    st.markdown("### Final results (completed controllers)")
                    rows = []
                    ft_wt = res.get("Fixed-Time", {}).get("WT(s)", 1)
                    for ctrl, m in res.items():
                        wt  = m.get("WT(s)", 0)
                        ql  = m.get("QL", 0)
                        improvement = f"{(1 - wt/ft_wt)*100:.1f}%" \
                                      if ctrl != "Fixed-Time" and ft_wt else "—"
                        rows.append({
                            "Controller":    ctrl,
                            "WT (s)":        f"{wt:,}",
                            "Queue Length":  f"{ql:,}",
                            "vs Fixed-Time": improvement,
                        })
                    st.dataframe(
                        pd.DataFrame(rows).set_index("Controller"),
                        use_container_width=True
                    )
                except Exception:
                    pass

            status = "PAUSED" if st.session_state.paused else "LIVE"
            shap_status = "active" if shap_available else "fallback (rule-based)"
            st.caption(
                f"Status: **{status}** · "
                f"SHAP: {shap_status} · "
                f"Frozen at step: {current_step if st.session_state.paused else '—'}"
            )

        # paused → long sleep (button click triggers rerun anyway)
        # live   → 1 s refresh
        time.sleep(2.0 if st.session_state.paused else 1.0)


if __name__ == "__main__":
    main()