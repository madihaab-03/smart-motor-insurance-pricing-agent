import pandas as pd
import streamlit as st
from fpdf import FPDF

from agents import (
    agent_4_portfolio_simulator,
    cal_data,
    champion_name,
    global_importance,
    metrics_summary,
    registry_db,
    run_agentic_pipeline,
)

st.set_page_config(
    page_title="Agentic Motor Insurance Pricing Engine",
    layout="wide",
)

st.title("Smart Risk-Based Motor Insurance Pricing & Explainability Engine")
st.caption(
    f"Conditional LangGraph Orchestration | Champion: Calibrated {champion_name} | "
    "Split Conformal Prediction | Layer 3 Profit & Elasticity Guardrail"
)

with st.sidebar:
    st.subheader("Agent Configuration")
    gemini_api_key = st.text_input(
        "Gemini API Key (Optional for Live LLM Reasoning)",
        type="password",
        help="Leave blank to use the built-in deterministic policy synthesizer, or enter a free Gemini API key.",
    )


def clean_pdf_text(text: str) -> str:
    cleaned = (
        str(text)
        .replace("—", "-")
        .replace("–", "-")
        .replace("₹", "INR ")
        .replace("’", "'")
        .replace("“", '"')
        .replace("”", '"')
    )
    return cleaned.encode("latin-1", errors="replace").decode("latin-1")


def generate_pdf_receipt(policy_id, verify_res, risk_res, advisor_res) -> bytes:
    pdf = FPDF()
    pdf.add_page()
    pdf.set_font("Arial", "B", 15)
    pdf.cell(0, 10, "Official Motor Insurance Quote Receipt", ln=True, align="C")
    pdf.ln(5)

    pdf.set_font("Arial", "", 11)
    pdf.cell(0, 8, clean_pdf_text(f"Policy / RC ID: {policy_id}"), ln=True)
    pdf.cell(
        0, 8, clean_pdf_text(f"Verification Status: {verify_res['badge']}"), ln=True
    )
    pdf.cell(
        0,
        8,
        clean_pdf_text(f"Underwriting Status: {risk_res['routing_status']}"),
        ln=True,
    )
    pdf.cell(
        0,
        8,
        clean_pdf_text(
            f"Predicted Claim Risk ({champion_name}): {risk_res['risk_prob']*100:.2f}%"
        ),
        ln=True,
    )
    pdf.ln(4)

    q = advisor_res["quote_info"]
    pdf.set_font("Arial", "B", 12)
    pdf.cell(0, 10, f"Final Annual Quote: INR {q['final_quote']:,}", ln=True)
    pdf.set_font("Arial", "", 11)
    pdf.cell(0, 8, f"Base Segment Rate: INR {q['base_rate']:,}", ln=True)
    pdf.cell(0, 8, f"Risk Adjustment: INR {q['risk_adjustment']:+,}", ln=True)
    pdf.cell(0, 8, f"Safety Discount: -INR {q['safety_discount']:,}", ln=True)
    pdf.cell(0, 8, f"No-Claim Bonus (NCB): -INR {q['ncb_discount']:,}", ln=True)
    pdf.cell(
        0,
        8,
        f"Voluntary Deductible Discount: -INR {q['deductible_discount']:,}",
        ln=True,
    )
    pdf.cell(
        0,
        8,
        f"Layer 3 Guardrail Adjustment: INR {q['guardrail_adjustment']:+,}",
        ln=True,
    )
    pdf.ln(5)

    pdf.set_font("Arial", "B", 11)
    pdf.cell(0, 8, "Model-Driven Counterfactual Savings Recommendations:", ln=True)
    pdf.set_font("Arial", "", 10)
    for tip in advisor_res["savings_tips"]:
        pdf.set_x(10)
        pdf.multi_cell(190, 7, clean_pdf_text(f"- {tip}"))

    raw_out = pdf.output(dest="S")
    if isinstance(raw_out, str):
        return raw_out.encode("latin-1")
    return bytes(raw_out)


tab1, tab2, tab3 = st.tabs(
    [
        "Customer Quote & Agent Portal",
        "Portfolio Profit & Stress Simulator",
        "ML Model Benchmarks & Actuarial Diagnostics",
    ]
)

with tab1:
    claim_rows = registry_db[registry_db["is_claim"] == 1]
    clean_rows = registry_db[registry_db["is_claim"] == 0]

    fraud_sample = claim_rows["policy_id"].iloc[0] if not claim_rows.empty else "N/A"
    if not clean_rows.empty:
        clean_row = clean_rows.iloc[0]
        clean_sample = clean_row["policy_id"]
        clean_desc = (
            f"{clean_sample} (Verified: {clean_row['fuel_type']}, "
            f"{clean_row['displacement']}cc)"
        )
    else:
        clean_desc = "N/A"

    col_input, col_output = st.columns([1, 1.3], gap="large")

    with col_input:
        st.subheader("Vehicle & Driver Details")
        policy_id = st.text_input(
            "Vehicle RC / Policy ID ('NEW' for First-Time Buyer)",
            value="NEW",
        )
        st.caption(
            f"Demo IDs: NEW (First-Time) | {clean_desc} | {fraud_sample} (Past Claim)"
        )

        driver_age_yrs = st.slider("Driver Age (Years)", 18, 75, 32)
        car_age_yrs = st.slider("Car Age (Years)", 0, 15, 2)
        fuel_type = st.selectbox("Fuel Type", ["Petrol", "CNG", "Diesel"])
        displacement = st.selectbox(
            "Engine Displacement (cc)", [796, 998, 1197, 1493, 1498], index=2
        )
        area_cluster = st.selectbox(
            "City / Area Cluster", [f"C{i}" for i in range(1, 23)], index=7
        )
        airbags = st.selectbox("Number of Airbags", [1, 2, 6], index=1)
        ncap_rating = st.selectbox("Global NCAP Safety Rating", [0, 2, 3, 4, 5], index=3)
        is_esc = st.radio(
            "Electronic Stability Control (ESC)", ["Yes", "No"], horizontal=True
        )
        claimed_ncb = st.selectbox(
            "Claimed No-Claim Bonus (%)", [0, 20, 25, 35, 45, 50], index=1
        )
        voluntary_deductible = st.checkbox("Opt for INR 2,500 Voluntary Deductible")

    user_inputs = {
        "area_cluster": area_cluster,
        "segment": "A"
        if displacement <= 1000
        else ("B2" if displacement <= 1200 else "C2"),
        "fuel_type": fuel_type,
        "is_esc": is_esc,
        "is_brake_assist": "Yes" if ncap_rating >= 3 else "No",
        "policy_tenure": 0.6,
        "age_of_car": round(car_age_yrs / 20.0, 2),
        "age_of_policyholder": round(driver_age_yrs / 100.0, 2),
        "population_density": 17000 if area_cluster in ["C8", "C14", "C2"] else 8500,
        "displacement": displacement,
        "airbags": airbags,
        "ncap_rating": ncap_rating,
    }

    state = run_agentic_pipeline(
        policy_id, user_inputs, claimed_ncb, voluntary_deductible, gemini_api_key
    )
    verify_res = state["verify_res"]
    risk_res = state["risk_res"]
    advisor_res = state["advisor_res"]

    with col_output:
        st.subheader("Multi-Agent Underwriting & Quote Breakdown")

        with st.expander("Live Conditional LangGraph Execution Trace", expanded=True):
            for step_log in state["trace"]:
                st.code(step_log, language="text")

        st.write(f"**Advisor Briefing:** {state['agent_narrative']}")
        if verify_res["status"] == "FRAUD_ALERT":
            st.error(f"**{verify_res['badge']}** — {verify_res['message']}")

        status_df = pd.DataFrame(
            [
                {
                    "Layer / Check": "Agent 1: VAHAN & IIB Verification",
                    "Outcome": verify_res["badge"],
                },
                {
                    "Layer / Check": "Agent 2: Conformal Uncertainty Routing",
                    "Outcome": risk_res["routing_status"],
                },
                {
                    "Layer / Check": "Layer 3: Profit & Elasticity Guardrail",
                    "Outcome": advisor_res["quote_info"]["guardrail_reason"],
                },
            ]
        )
        st.table(status_df)

        q = advisor_res["quote_info"]
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Final Annual Quote", f"INR {q['final_quote']:,}")
        m2.metric(f"{champion_name} Claim Risk", f"{risk_res['risk_prob']*100:.2f}%")
        m3.metric("Expected Claim Loss", f"INR {q['expected_loss']:,}")
        m4.metric("Est. Conversion Rate", f"{q['conversion_prob']}%")

        receipt_rows = [
            {
                "Component": "Base Vehicle Segment Rate",
                "Amount": f"INR {q['base_rate']:,}",
            },
            {
                "Component": "AI Risk Profile Adjustment",
                "Amount": f"INR {q['risk_adjustment']:+,}",
            },
            {
                "Component": "Safety Features Discount",
                "Amount": f"-INR {q['safety_discount']:,}",
            },
            {
                "Component": f"Verified No-Claim Bonus ({verify_res['verified_ncb']}%)",
                "Amount": f"-INR {q['ncb_discount']:,}",
            },
            {
                "Component": "Voluntary Deductible Discount",
                "Amount": f"-INR {q['deductible_discount']:,}",
            },
            {
                "Component": "Layer 3 Profit / Elasticity Adjustment",
                "Amount": f"INR {q['guardrail_adjustment']:+,}",
            },
            {
                "Component": "FINAL PAYABLE PREMIUM",
                "Amount": f"INR {q['final_quote']:,}",
            },
        ]
        st.table(pd.DataFrame(receipt_rows))

        if advisor_res["shap_receipt"]:
            st.markdown("**Feature Attribution on Quote (TreeSHAP in INR):**")
            shap_df = pd.DataFrame(
                list(advisor_res["shap_receipt"].items()),
                columns=["Factor", "Rupee_Impact"],
            ).set_index("Factor")
            st.bar_chart(shap_df)

        st.markdown("**Model-Driven Counterfactual Savings Recommendations:**")
        if advisor_res["counterfactuals"]:
            cf_df = pd.DataFrame(advisor_res["counterfactuals"]).rename(
                columns={
                    "action": "Recommended Change",
                    "new_risk_pct": "Recalculated Risk (%)",
                    "new_quote": "New Quote (INR)",
                    "savings": "Exact Savings (INR)",
                }
            )
            st.table(cf_df)
        else:
            st.write("Maximum safety and deductible optimizations are already active.")

        pdf_bytes = generate_pdf_receipt(policy_id, verify_res, risk_res, advisor_res)
        st.download_button(
            label="Download Quote Receipt (PDF)",
            data=pdf_bytes,
            file_name=f"Insurance_Quote_{policy_id}.pdf",
            mime="application/pdf",
        )

with tab2:
    st.subheader("Competitive Market Profit & Stress-Test Simulator")
    s1, s2 = st.columns(2)
    monsoon_surge = s1.slider("Monsoon Claim Surge (+% Accidents)", 0, 40, 0, step=5)
    inflation_surge = s2.slider(
        "Spare-Parts Inflation (+% Repair Cost)", 0, 30, 0, step=5
    )

    sim_res = agent_4_portfolio_simulator(monsoon_surge, inflation_surge)

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Flat Pricing Net Profit", f"INR {sim_res['flat_profit']:,}")
    k2.metric(
        "AI Pricing Net Profit",
        f"INR {sim_res['ai_profit']:,}",
        f"+INR {sim_res['profit_gain']:,}",
    )
    k3.metric("Flat Pricing Retention", f"{sim_res['flat_retention_pct']}%")
    k4.metric("AI Pricing Retention", f"{sim_res['ai_retention_pct']}%")

    chart_df = pd.DataFrame(
        {
            "Pricing Strategy": ["Flat Pricing", "AI Risk-Based Pricing"],
            "Net Profit (INR)": [sim_res["flat_profit"], sim_res["ai_profit"]],
        }
    ).set_index("Pricing Strategy")
    st.bar_chart(chart_df)

    st.dataframe(sim_res["fairness_df"], use_container_width=True)

with tab3:
    st.subheader("Model Benchmark & Actuarial Calibration Diagnostics")
    st.write(
        "Evaluation on held-out 20% stratified test set (11,719 policies) across 19 raw and domain-engineered features."
    )

    if metrics_summary:
        st.table(pd.DataFrame(metrics_summary))

    c1, c2 = st.columns(2)
    with c1:
        st.markdown(f"**Global TreeSHAP Feature Importance ({champion_name})**")
        if not global_importance.empty:
            imp_df = global_importance.head(12).set_index("Feature")
            st.bar_chart(imp_df)
    with c2:
        st.markdown(f"**Reliability / Calibration Curve ({champion_name})**")
        if cal_data:
            cal_df = pd.DataFrame({
                "Predicted Probability": cal_data["prob_pred"],
                "Observed Claim Frequency": cal_data["prob_true"]
            }).set_index("Predicted Probability")
            st.line_chart(cal_df)

