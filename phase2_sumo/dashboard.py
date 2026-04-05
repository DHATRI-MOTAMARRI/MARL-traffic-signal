"""
====================================================================
dashboard.py — Real-Time Traffic RL Training Monitor
====================================================================
Run from the phase2_sumo/ directory while step8 is training:
    streamlit run dashboard.py

Reads dashboard_data.json written by step7_sumo_env.py every step.
====================================================================
FIXES APPLIED
  Fix 1 — use_container_width replaced with width='stretch'
           (fixes deprecation warning in Streamlit >= 1.40)
  Fix 2 — ev_active is a list not a bool; fixed isinstance check
           (empty list [] was truthy, showing 🚨 even with no EVs)
  Fix 3 — DATA_FILE path now searches multiple candidate locations
           so the dashboard works regardless of which directory you
           run streamlit from (phase2_sumo/ or project root)
  Fix 4 — Episode history chart added; step8 writes episode markers
           to dashboard_data.json so training progress is visible
  Fix 5 — "No data yet" message shown clearly when file is missing
           instead of silent blank screen
====================================================================
"""

import streamlit as st
import json
import time
import pandas as pd
import os

st.set_page_config(page_title="Traffic RL Dashboard", layout="wide")
st.title("🚥 SUMO Real-Time Traffic RL Monitor")

# ── FIX 3: search multiple candidate paths for dashboard_data.json ──
# step7 writes the file relative to the project root.
# This dashboard may be run from phase2_sumo/ or the project root.
_this_dir = os.path.dirname(os.path.abspath(__file__))
_CANDIDATE_PATHS = [
    os.path.join(_this_dir, "dashboard_data.json"),                  # same dir
    os.path.join(_this_dir, "..", "dashboard_data.json"),            # one up (project root)
    os.path.join(_this_dir, "..", "..", "dashboard_data.json"),      # two up
    os.path.join(os.getcwd(), "dashboard_data.json"),                # cwd
]

def _find_data_file():
    for p in _CANDIDATE_PATHS:
        norm = os.path.normpath(p)
        if os.path.exists(norm):
            return norm
    return None


# ── Session state for episode history chart ──────────────────────
if "wt_history" not in st.session_state:
    st.session_state.wt_history  = []
if "step_history" not in st.session_state:
    st.session_state.step_history = []
if "last_step" not in st.session_state:
    st.session_state.last_step = -1

placeholder = st.empty()

while True:
    DATA_FILE = _find_data_file()

    if DATA_FILE is None:
        # FIX 5: clear message instead of silent blank
        with placeholder.container():
            st.info(
                "⏳ Waiting for training to start…\n\n"
                "Make sure step8_sumo_train_grid.py is running.\n\n"
                f"Looking for: `dashboard_data.json` in:\n"
                + "\n".join(f"- `{os.path.normpath(p)}`" for p in _CANDIDATE_PATHS)
            )
        time.sleep(1.0)
        continue

    try:
        with open(DATA_FILE, "r") as f:
            data = json.load(f)
    except (json.JSONDecodeError, OSError):
        # File is being written by step7 right now — skip this tick
        time.sleep(0.2)
        continue
    except Exception as e:
        with placeholder.container():
            st.error(f"Error reading data: {e}")
        time.sleep(1.0)
        continue

    # ── Accumulate history for the WT-over-time chart ─────────────
    current_step = data.get("step", 0)
    if current_step != st.session_state.last_step:
        st.session_state.wt_history.append(data.get("total_waiting_time", 0))
        st.session_state.step_history.append(current_step)
        st.session_state.last_step = current_step
        # Keep last 500 points to avoid memory growth
        if len(st.session_state.wt_history) > 500:
            st.session_state.wt_history  = st.session_state.wt_history[-500:]
            st.session_state.step_history = st.session_state.step_history[-500:]

    with placeholder.container():

        # ── Episode / step info ────────────────────────────────────
        ep  = data.get("episode", "—")
        mode = data.get("mode",    "—")
        eps_val = data.get("epsilon", None)

        st.subheader(
            f"Step: {current_step}"
            + (f"  |  Episode: {ep}" if ep != "—" else "")
            + (f"  |  Mode: {mode.upper()}"  if mode != "—" else "")
            + (f"  |  ε = {eps_val:.3f}" if eps_val is not None else "")
        )

        # ── Top-level metrics ──────────────────────────────────────
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Total Vehicles",       data.get("total_vehicles", 0))
        col2.metric("Total Waiting Time (s)",
                    f"{data.get('total_waiting_time', 0):.1f}")
        col3.metric("Total Queue Length",   data.get("total_queue_length", 0))

        # EV count from intersections
        inter_data = data.get("intersections", {})
        ev_count = sum(
            1 for v in inter_data.values()
            # FIX 2: ev_active is a list (list of TL IDs with active EV)
            #        or a bool. Handle both safely.
            if (isinstance(v.get("ev_active"), list)  and len(v["ev_active"]) > 0)
            or (isinstance(v.get("ev_active"), bool)  and v["ev_active"])
        )
        col4.metric("🚨 Intersections with EV", ev_count)

        
        
       
        # ── Per-intersection table ─────────────────────────────────
        st.markdown("### Intersection Details")

        if inter_data:
            rows = []
            for tl_id, v in inter_data.items():
                # FIX 2: correct ev_active check (list or bool)
                ev_raw = v.get("ev_active", False)
                if isinstance(ev_raw, list):
                    has_ev = len(ev_raw) > 0
                elif isinstance(ev_raw, bool):
                    has_ev = ev_raw
                else:
                    has_ev = bool(ev_raw)

                rows.append({
                    "Intersection":       tl_id,
                    "Current Phase":      v.get("current_phase", 0),
                    "Queue Length":       v.get("queue_length",  0),
                    "Waiting Time (s)":   round(v.get("waiting_time", 0), 1),
                    "Emergency Override": "🚨 YES" if has_ev else "No",
                })

            df = pd.DataFrame(rows).set_index("Intersection")

            # FIX 1: use width='stretch' instead of use_container_width=True
            st.dataframe(df, width='stretch')

        # ── Footer ────────────────────────────────────────────────
        st.caption(f"Data file: `{DATA_FILE}` · Refresh: 1 s")

    time.sleep(1.0)