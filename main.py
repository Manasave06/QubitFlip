import uuid
from datetime import datetime
from pathlib import Path
from math import sqrt

import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st
from qiskit import QuantumCircuit, transpile
from qiskit.quantum_info import Statevector
from qiskit_aer import AerSimulator
from qiskit_aer.noise import NoiseModel, depolarizing_error, ReadoutError

# =========================================================
# QUBITFLIP QUANTUM LAB
# =========================================================

BASE_DIR = Path(__file__).resolve().parent
DETAILS_FILE = BASE_DIR / "experiment_history.csv"
SUMMARY_FILE = BASE_DIR / "experiment_summary.csv"

GATES = ["H", "X", "Y", "Z", "S", "T"]

st.set_page_config(
    page_title="QubitFlip | Quantum Lab",
    page_icon="⚛️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# =========================================================
# THEME
# =========================================================

st.markdown("""
<style>
.stApp { background-color: #0b1120; color: #e5edf8; }
[data-testid="stSidebar"] {
    background-color: #111c30;
    border-right: 1px solid #263650;
}
[data-testid="stHeader"] { background-color: rgba(11,17,32,.95); }
h1,h2,h3 { color: #f1f5f9 !important; }
p,label,.stMarkdown { color: #cbd5e1; }
div[data-testid="stMetric"] {
    background-color: #142238; border: 1px solid #263b55;
    padding: 16px; border-radius: 12px;
}
div[data-testid="stMetricLabel"] { color: #9fb3ca; }
div[data-testid="stMetricValue"] { color: #5eead4; }
div.stButton > button {
    background-color: #0f766e; color: white;
    border: 1px solid #2dd4bf; border-radius: 9px; min-height: 40px;
}
div.stButton > button:hover {
    background-color: #115e59; color: white; border-color: #5eead4;
}
.hero {
    background: linear-gradient(120deg,#132743,#123b43);
    padding: 24px; border-radius: 16px; border: 1px solid #285465;
    margin-bottom: 18px;
}
.hero-title { color: #f0fdfa; font-size: 30px; font-weight: 750; }
.hero-subtitle { color: #a7f3d0; font-size: 14px; }
.section-note {
    background-color: #142238; padding: 13px; border-radius: 9px;
    border-left: 4px solid #2dd4bf; margin-bottom: 15px;
}
footer { visibility: hidden; }
</style>
""", unsafe_allow_html=True)


# =========================================================
# FILE HELPERS
# =========================================================

def load_csv(path):
    """Read a CSV file safely; return an empty DataFrame if unavailable."""
    if not path.exists() or path.stat().st_size == 0:
        return pd.DataFrame()
    try:
        return pd.read_csv(path)
    except (pd.errors.EmptyDataError, pd.errors.ParserError, OSError):
        return pd.DataFrame()


def append_csv(frame, path):
    """Append rows without replacing earlier experiments."""
    if frame.empty:
        return
    needs_header = not path.exists() or path.stat().st_size == 0
    frame.to_csv(path, mode="a", header=needs_header, index=False)


# =========================================================
# QUANTUM HELPERS
# =========================================================

def apply_gate(circuit, gate):
    gate_methods = {
        "H": circuit.h,
        "X": circuit.x,
        "Y": circuit.y,
        "Z": circuit.z,
        "S": circuit.s,
        "T": circuit.t,
    }
    if gate not in gate_methods:
        raise ValueError(f"Unsupported gate: {gate}")
    gate_methods[gate](0)


def parse_gates(text):
    gates = [part.strip().upper() for part in text.split(",") if part.strip()]
    if not gates:
        raise ValueError("Enter at least one gate.")
    invalid = [gate for gate in gates if gate not in GATES]
    if invalid:
        raise ValueError(
            "Invalid gate(s): " + ", ".join(invalid)
            + ". Allowed gates: H, X, Y, Z, S, T."
        )
    return gates


def build_circuit(gates, measure=True):
    circuit = QuantumCircuit(1, 1 if measure else 0)
    for gate in gates:
        apply_gate(circuit, gate)
    if measure:
        circuit.measure(0, 0)
    return circuit


def get_theoretical_probabilities(gates):
    circuit = QuantumCircuit(1)
    for gate in gates:
        apply_gate(circuit, gate)
    state = Statevector.from_instruction(circuit)
    probs = state.probabilities()
    return {"Heads": float(probs[0] * 100), "Tails": float(probs[1] * 100)}


def run_quantum_experiment(gates, shots):
    circuit = build_circuit(gates, measure=True)
    simulator = AerSimulator()
    compiled = transpile(circuit, simulator)
    result = simulator.run(compiled, shots=int(shots), memory=True).result()
    memory = result.get_memory()
    # One measured classical bit: 0 = Heads, 1 = Tails
    outcomes = [int(bit.strip()[-1]) for bit in memory]
    return circuit, outcomes


def run_noisy_quantum_experiment(gates, shots, gate_error_rate=0.01, readout_error_rate=0.02):
    """Run the selected circuit with simulated gate and readout errors."""
    circuit = build_circuit(gates)
    noise_model = NoiseModel()

    gate_error = depolarizing_error(gate_error_rate, 1)
    noise_model.add_all_qubit_quantum_error(
        gate_error, ["h", "x", "y", "z", "s", "t"]
    )

    readout_error = ReadoutError([
        [1 - readout_error_rate, readout_error_rate],
        [readout_error_rate, 1 - readout_error_rate],
    ])
    noise_model.add_all_qubit_readout_error(readout_error)

    simulator = AerSimulator(noise_model=noise_model)
    compiled = transpile(circuit, simulator)
    result = simulator.run(compiled, shots=int(shots)).result()
    counts = result.get_counts()
    return circuit, int(counts.get("0", 0)), int(counts.get("1", 0))


def wilson_interval(successes, total, z=1.96):
    """Approximate 95% Wilson interval for an observed proportion."""
    if total <= 0:
        return 0.0, 0.0
    p = successes / total
    denominator = 1 + z**2 / total
    center = (p + z**2 / (2 * total)) / denominator
    margin = z * sqrt(p * (1 - p) / total + z**2 / (4 * total**2)) / denominator
    return max(0, center - margin) * 100, min(1, center + margin) * 100


def save_experiment(gates, outcomes):
    """Persist one summary row and one row per toss."""
    experiment_id = str(uuid.uuid4())[:8]
    timestamp = datetime.now().astimezone().isoformat(timespec="seconds")
    total = len(outcomes)
    heads = outcomes.count(0)
    tails = outcomes.count(1)
    heads_pct = heads / total * 100
    tails_pct = tails / total * 100
    theory = get_theoretical_probabilities(gates)
    ci_low, ci_high = wilson_interval(heads, total)
    gate_text = " → ".join(gates)

    details = pd.DataFrame({
        "experiment_id": [experiment_id] * total,
        "timestamp": [timestamp] * total,
        "gate_sequence": [gate_text] * total,
        "toss_number": range(1, total + 1),
        "measurement_bit": outcomes,
        "coin_outcome": ["Heads" if bit == 0 else "Tails" for bit in outcomes],
    })

    summary = pd.DataFrame([{
        "experiment_id": experiment_id,
        "timestamp": timestamp,
        "gate_sequence": gate_text,
        "total_trials": total,
        "heads": heads,
        "tails": tails,
        "heads_percentage": round(heads_pct, 4),
        "tails_percentage": round(tails_pct, 4),
        "theoretical_heads_percentage": round(theory["Heads"], 4),
        "theoretical_tails_percentage": round(theory["Tails"], 4),
        "confidence_lower_heads": round(ci_low, 4),
        "confidence_upper_heads": round(ci_high, 4),
        "fairness_drift_percentage_points": round(abs(heads_pct - 50), 4),
    }])

    append_csv(details, DETAILS_FILE)
    append_csv(summary, SUMMARY_FILE)

    return {
        "experiment_id": experiment_id,
        "timestamp": timestamp,
        "gates": gates,
        "gate_text": gate_text,
        "outcomes": outcomes,
        "total": total,
        "heads": heads,
        "tails": tails,
        "heads_pct": heads_pct,
        "tails_pct": tails_pct,
        "theory": theory,
        "ci_low": ci_low,
        "ci_high": ci_high,
        "circuit_text": str(build_circuit(gates).draw()),
    }


# =========================================================
# SESSION STATE
# =========================================================

if "latest_experiment" not in st.session_state:
    st.session_state.latest_experiment = None

# =========================================================
# SIDEBAR CONTROLS
# =========================================================

with st.sidebar:
    st.markdown("## ⚛️ QUBITFLIP")
    st.caption("QUANTUM EXPERIMENT LAB")
    st.divider()
    st.markdown("### Experiment Controls")

    selected_gates = st.multiselect(
        "Select gates in application order",
        options=GATES,
        default=["H"],
        key="run_gates",
        help="Gates are applied in the order you select them.",
    )

    shots = st.number_input(
        "Number of trials",
        min_value=1,
        max_value=10000,
        value=100,
        step=1,
        key="run_shots",
    )

    st.caption("H: Hadamard · X: Bit flip · Y: Bit/phase flip")
    st.caption("Z: Phase flip · S/T: Phase gates")

    run_button = st.button("▶ Run and Save Experiment", use_container_width=True)
    st.divider()
    st.markdown("### Quick Guide")
    st.caption("1. Select one or more gates.")
    st.caption("2. Choose the number of trials.")
    st.caption("3. Run and save the experiment.")
    st.caption("4. Compare results in the tabs.")


# =========================================================
# RUN AND SAVE
# =========================================================

if run_button:
    if not selected_gates:
        st.sidebar.error("Select at least one gate.")
    else:
        try:
            with st.spinner("Executing circuit and saving measurements..."):
                _, outcomes = run_quantum_experiment(selected_gates, shots)
                experiment = save_experiment(selected_gates, outcomes)
            st.session_state.latest_experiment = experiment
            st.sidebar.success(f'Saved experiment {experiment["experiment_id"]}')
        except Exception as exc:
            st.sidebar.error(f"Experiment failed: {exc}")


# =========================================================
# HEADER AND SUMMARY CARDS
# =========================================================

history = load_csv(SUMMARY_FILE)
details = load_csv(DETAILS_FILE)
latest = st.session_state.latest_experiment

total_experiments = len(history)
total_saved_trials = (
    int(pd.to_numeric(history["total_trials"], errors="coerce").fillna(0).sum())
    if not history.empty and "total_trials" in history.columns else 0
)

st.markdown("""
<div class="hero">
  <div class="hero-title">⚛️ QubitFlip Quantum Lab</div>
  <div class="hero-subtitle">
    Explore quantum gates, measurement probabilities and experiment history.
  </div>
</div>
""", unsafe_allow_html=True)

m1, m2, m3, m4 = st.columns(4)
m1.metric("Saved Experiments", total_experiments)
m2.metric("Saved Trials", f"{total_saved_trials:,}")
m3.metric("Latest Gate Sequence", latest["gate_text"] if latest else "—")
m4.metric("Latest Heads", f'{latest["heads_pct"]:.2f}%' if latest else "—")

st.caption("Python · Streamlit · Qiskit · Qiskit Aer · Matplotlib · Pandas")
st.divider()

tab_run, tab_analyzer, tab_compare, tab_saved, tab_noise = st.tabs([
    "Run Experiment",
    "Gate Analyzer",
    "Compare History",
    "Saved Results",
    "Noisy vs Ideal"
])


# =========================================================
# TAB 1: RUN EXPERIMENT
# =========================================================

with tab_run:
    st.header("Run Quantum Experiment")
    st.markdown(
        '<div class="section-note">Configure gates in the sidebar, run a circuit, '
        'and inspect its measurements and statistical plots.</div>',
        unsafe_allow_html=True,
    )

    if latest is None:
        st.info("No experiment has been run in this session. Use the sidebar to start.")
    else:
        st.caption(
            f'Experiment ID: {latest["experiment_id"]} · '
            f'Gates: {latest["gate_text"]} · {latest["timestamp"]}'
        )
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Total Trials", latest["total"])
        c2.metric("Heads (0)", latest["heads"])
        c3.metric("Tails (1)", latest["tails"])
        c4.metric("Theoretical Heads", f'{latest["theory"]["Heads"]:.2f}%')

        left, right = st.columns(2)
        with left:
            st.subheader("Quantum Circuit")
            st.code(latest["circuit_text"], language="text")
        with right:
            st.subheader("Observed Outcome Percentages")
            fig, ax = plt.subplots(figsize=(5, 3.5))
            bars = ax.bar(["Heads", "Tails"], [latest["heads_pct"], latest["tails_pct"]])
            ax.bar_label(bars, labels=[f'{latest["heads_pct"]:.1f}%', f'{latest["tails_pct"]:.1f}%'])
            ax.set_ylim(0, 110)
            ax.set_ylabel("Percentage")
            ax.grid(axis="y", alpha=0.2)
            fig.tight_layout()
            st.pyplot(fig)
            plt.close(fig)

        st.subheader("Observed Measurement Counts")
        fig, ax = plt.subplots(figsize=(8, 3.3))
        bars = ax.bar(["Heads", "Tails"], [latest["heads"], latest["tails"]])
        ax.bar_label(bars)
        ax.set_ylabel("Number of outcomes")
        ax.grid(axis="y", alpha=0.2)
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

        st.subheader("Cumulative Probability by Trial")
        cumulative_heads, cumulative_tails = [], []
        h_count = t_count = 0
        for index, bit in enumerate(latest["outcomes"], start=1):
            if bit == 0:
                h_count += 1
            else:
                t_count += 1
            cumulative_heads.append(h_count / index * 100)
            cumulative_tails.append(t_count / index * 100)

        fig, ax = plt.subplots(figsize=(9, 3.5))
        x = range(1, latest["total"] + 1)
        ax.plot(x, cumulative_heads, label="Heads")
        ax.plot(x, cumulative_tails, label="Tails")
        ax.axhline(50, linestyle="--", label="50% reference")
        ax.set_xlabel("Trial number")
        ax.set_ylabel("Cumulative percentage")
        ax.set_ylim(0, 100)
        ax.legend()
        ax.grid(alpha=0.2)
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

        st.subheader("Statistical Analysis")
        st.write(f'Theoretical Heads probability: {latest["theory"]["Heads"]:.2f}%')
        st.write(f'Observed Heads percentage: {latest["heads_pct"]:.2f}%')
        st.write(f'Observed Tails percentage: {latest["tails_pct"]:.2f}%')
        st.write(f'Approximate 95% Wilson interval for Heads: {latest["ci_low"]:.2f}%–{latest["ci_high"]:.2f}%')
        st.caption("The Wilson interval estimates sampling uncertainty; it does not prove a circuit is fair.")

        latest_table = pd.DataFrame({
            "Trial": range(1, latest["total"] + 1),
            "Measurement bit": latest["outcomes"],
            "Outcome": ["Heads" if bit == 0 else "Tails" for bit in latest["outcomes"]],
        })
        with st.expander("View individual measurements"):
            st.dataframe(latest_table, use_container_width=True, hide_index=True)

        st.download_button(
            "Download Latest Experiment CSV",
            data=latest_table.to_csv(index=False).encode("utf-8"),
            file_name=f'qubitflip_{latest["experiment_id"]}.csv',
            mime="text/csv",
            key="download_latest",
        )


# =========================================================
# TAB 2: GATE IMPACT ANALYZER
# =========================================================

with tab_analyzer:
    st.header("Gate Impact Analyzer")
    st.write("Compare ideal theoretical probabilities for two one-qubit gate sequences.")
    st.caption("Enter gates separated by commas. Example: H,X,H")

    col_a, col_b = st.columns(2)
    with col_a:
        text_a = st.text_input("Experiment A sequence", value="H", key="analyzer_a")
    with col_b:
        text_b = st.text_input("Experiment B sequence", value="H,H", key="analyzer_b")

    if st.button("Compare Gate Sequences", key="analyze_gates"):
        try:
            gates_a = parse_gates(text_a)
            gates_b = parse_gates(text_b)
            pa = get_theoretical_probabilities(gates_a)
            pb = get_theoretical_probabilities(gates_b)

            col_a, col_b = st.columns(2)
            with col_a:
                st.subheader("Experiment A")
                st.code(" → ".join(gates_a))
                st.metric("Heads", f'{pa["Heads"]:.2f}%')
                st.metric("Tails", f'{pa["Tails"]:.2f}%')
            with col_b:
                st.subheader("Experiment B")
                st.code(" → ".join(gates_b))
                st.metric("Heads", f'{pb["Heads"]:.2f}%')
                st.metric("Tails", f'{pb["Tails"]:.2f}%')

            comparison = pd.DataFrame({
                "Experiment A": [pa["Heads"], pa["Tails"]],
                "Experiment B": [pb["Heads"], pb["Tails"]],
            }, index=["Heads", "Tails"])
            st.subheader("Theoretical Probability Comparison")
            st.bar_chart(comparison)
            st.metric("Heads probability change (B − A)", f'{pb["Heads"] - pa["Heads"]:+.2f} percentage points')
            st.caption("These are ideal theoretical probabilities, not newly sampled measurements.")
        except ValueError as exc:
            st.error(str(exc))


# =========================================================
# TAB 3: COMPARE SAVED EXPERIMENTS (FIXED)
# =========================================================

with tab_compare:
    st.header("Compare Experiment History")
    st.caption(f"Summary file: {SUMMARY_FILE}")

    # Reload from disk each time Streamlit reruns the app.
    history = load_csv(SUMMARY_FILE)

    if history.empty:
        st.warning("No readable experiment summaries found.")
        if SUMMARY_FILE.exists():
            st.info("The summary file exists but is empty or could not be read.")
        else:
            st.info("The summary CSV will be created when you run and save an experiment.")
    else:
        st.success(f"Loaded {len(history)} saved experiment(s).")
        required = {
            "experiment_id", "gate_sequence", "total_trials", "heads",
            "tails", "heads_percentage", "tails_percentage"
        }
        missing = required - set(history.columns)

        if missing:
            st.error("The summary CSV is missing columns: " + ", ".join(sorted(missing)))
            st.info("If this is an old CSV created by a different code version, back it up and rename it before running new experiments.")
        else:
            history = history.reset_index(drop=True)
            # Include the row number in labels so repeated gate sequences remain distinct.
            history["display_label"] = history.apply(
                lambda row: (
                    f'Run {row.name + 1} | {row["experiment_id"]} | '
                    f'{row["gate_sequence"]} | {row["total_trials"]} trials'
                ),
                axis=1,
            )

            with st.expander("Inspect all loaded summaries"):
                st.dataframe(history.drop(columns=["display_label"]), use_container_width=True, hide_index=True)

            if len(history) < 2:
                st.warning("Only one saved experiment is available. Run and save a second experiment.")
            else:
                labels = history["display_label"].tolist()
                col_a, col_b = st.columns(2)
                with col_a:
                    selected_a = st.selectbox("First experiment", labels, index=0, key="compare_first")
                with col_b:
                    selected_b = st.selectbox("Second experiment", labels, index=1, key="compare_second")

                if selected_a == selected_b:
                    st.warning("Choose two different saved experiments.")
                else:
                    row_a = history.loc[history["display_label"] == selected_a].iloc[0]
                    row_b = history.loc[history["display_label"] == selected_b].iloc[0]

                    comparison = pd.DataFrame({
                        "Metric": [
                            "Gate sequence", "Total trials", "Heads", "Tails",
                            "Heads percentage", "Tails percentage",
                            "Theoretical Heads percentage",
                        ],
                        "Experiment A": [
                            row_a["gate_sequence"], row_a["total_trials"],
                            row_a["heads"], row_a["tails"],
                            row_a["heads_percentage"], row_a["tails_percentage"],
                            row_a.get("theoretical_heads_percentage", float("nan")),
                        ],
                        "Experiment B": [
                            row_b["gate_sequence"], row_b["total_trials"],
                            row_b["heads"], row_b["tails"],
                            row_b["heads_percentage"], row_b["tails_percentage"],
                            row_b.get("theoretical_heads_percentage", float("nan")),
                        ],
                    })

                    st.subheader("Measured Results")
                    st.dataframe(comparison, use_container_width=True, hide_index=True)

                    col_a, col_b = st.columns(2)
                    with col_a:
                        st.metric("Experiment A Heads", f'{float(row_a["heads_percentage"]):.2f}%')
                        st.metric("Experiment A Tails", f'{float(row_a["tails_percentage"]):.2f}%')
                    with col_b:
                        st.metric("Experiment B Heads", f'{float(row_b["heads_percentage"]):.2f}%')
                        st.metric("Experiment B Tails", f'{float(row_b["tails_percentage"]):.2f}%')

                    chart_data = pd.DataFrame({
                        "Experiment A": [
                            float(row_a["heads_percentage"]),
                            float(row_a["tails_percentage"]),
                        ],
                        "Experiment B": [
                            float(row_b["heads_percentage"]),
                            float(row_b["tails_percentage"]),
                        ],
                    }, index=["Heads", "Tails"])

                    st.subheader("Measured Percentage Comparison")
                    st.bar_chart(chart_data)

                    delta = float(row_b["heads_percentage"]) - float(row_a["heads_percentage"])
                    st.metric("Heads percentage change (B − A)", f"{delta:+.2f} percentage points")


# =========================================================
# TAB 4: SAVED RESULTS
# =========================================================

with tab_saved:
    st.header("Saved Results & Experiment History")
    st.write("Each experiment summary and each individual toss is stored in CSV files beside main.py.")

    history = load_csv(SUMMARY_FILE)
    details = load_csv(DETAILS_FILE)

    st.subheader("Experiment Summaries")
    if history.empty:
        st.info("No saved summaries yet.")
    else:
        st.dataframe(history, use_container_width=True, hide_index=True)
        st.download_button(
            "Download All Experiment Summaries",
            data=history.to_csv(index=False).encode("utf-8"),
            file_name="experiment_summary.csv",
            mime="text/csv",
            key="download_all_summaries",
        )

    st.divider()
    st.subheader("Individual Toss Records")
    if details.empty:
        st.info("No individual toss records yet.")
    else:
        st.caption(f'{len(details):,} individual toss records saved. Showing the latest 100.')
        st.dataframe(details.tail(100), use_container_width=True, hide_index=True)
        st.download_button(
            "Download All Individual Toss Records",
            data=details.to_csv(index=False).encode("utf-8"),
            file_name="experiment_history.csv",
            mime="text/csv",
            key="download_all_details",
        )

    st.divider()
    st.subheader("CSV Storage Locations")
    st.code(f"{SUMMARY_FILE}\n{DETAILS_FILE}", language="text")



# =========================================================
# TAB 5: NOISY VS IDEAL COMPARISON
# =========================================================

with tab_noise:
    st.header("Noisy vs Ideal Coin Comparison")
    st.write("Compare the same gate sequence with and without simulated quantum noise.")
    st.info("This is a software noise model, not a real quantum hardware experiment.")

    noise_col1, noise_col2 = st.columns(2)
    with noise_col1:
        gate_error_rate = st.slider(
            "Gate depolarizing error (%)", 0.0, 10.0, 1.0, 0.5,
            key="noise_gate_error"
        ) / 100.0
    with noise_col2:
        readout_error_rate = st.slider(
            "Measurement readout error (%)", 0.0, 20.0, 2.0, 0.5,
            key="noise_readout_error"
        ) / 100.0

    gate_label = " → ".join(selected_gates) if selected_gates else "none selected"
    st.caption(f"Using sidebar gates: {gate_label}; trials: {shots:,}.")

    if st.button("Run Ideal vs Noisy Comparison", key="run_noise_comparison"):
        if not selected_gates:
            st.error("Select at least one gate in the sidebar first.")
        else:
            try:
                with st.spinner("Running ideal and noisy simulations..."):
                    _, ideal_outcomes = run_quantum_experiment(selected_gates, shots)
                    _, noisy_heads, noisy_tails = run_noisy_quantum_experiment(
                        selected_gates, shots, gate_error_rate, readout_error_rate
                    )

                ideal_heads = ideal_outcomes.count(0)
                ideal_tails = ideal_outcomes.count(1)
                ideal_heads_pct = ideal_heads / shots * 100
                ideal_tails_pct = ideal_tails / shots * 100
                noisy_heads_pct = noisy_heads / shots * 100
                noisy_tails_pct = noisy_tails / shots * 100

                comparison = pd.DataFrame({
                    "Simulator": ["Ideal", "Noisy"],
                    "Heads": [ideal_heads, noisy_heads],
                    "Tails": [ideal_tails, noisy_tails],
                    "Heads (%)": [ideal_heads_pct, noisy_heads_pct],
                    "Tails (%)": [ideal_tails_pct, noisy_tails_pct],
                })
                st.subheader("Measured Results")
                st.dataframe(comparison, use_container_width=True, hide_index=True)

                chart = pd.DataFrame({
                    "Ideal": [ideal_heads_pct, ideal_tails_pct],
                    "Noisy": [noisy_heads_pct, noisy_tails_pct],
                }, index=["Heads", "Tails"])
                st.subheader("Ideal vs Noisy Percentage Comparison")
                st.bar_chart(chart)

                left, right = st.columns(2)
                left.metric("Change in Heads", f"{noisy_heads_pct - ideal_heads_pct:+.2f} percentage points")
                right.metric("Change in Tails", f"{noisy_tails_pct - ideal_tails_pct:+.2f} percentage points")
                st.caption(
                    "The ideal and noisy runs use independent random samples. "
                    "Small differences can occur even with noise set to 0%."
                )
                st.download_button(
                    "Download Noisy vs Ideal CSV",
                    data=comparison.to_csv(index=False).encode("utf-8"),
                    file_name="qubitflip_noisy_vs_ideal.csv",
                    mime="text/csv",
                    key="download_noise_comparison",
                )
            except Exception as error:
                st.error(f"Noise comparison failed: {error}")


st.divider()
st.caption(
    "QubitFlip Quantum Lab · Local Qiskit Aer simulation. "
    "For this demonstration, measurement bit 0 is labelled Heads and bit 1 Tails."
)
