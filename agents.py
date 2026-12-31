import time
import joblib
import numpy as np
import pandas as pd

artifacts = joblib.load("models/pricing_artifacts.pkl")
registry_db = pd.read_csv("models/registry_db.csv")

preprocessor = artifacts["preprocessor"]
baseline_model = artifacts["baseline_model"]
champion_raw = artifacts["lgbm_raw"]
champion_cal = artifacts["calibrated_lgbm"]
champion_name = artifacts.get("champion_name", "XGBoost")
explainer = artifacts["explainer"]
features = artifacts["features"]
conformal_q90 = artifacts["conformal_q90"]
metrics_summary = artifacts.get("metrics_summary", [])
global_importance = artifacts.get("global_importance", pd.DataFrame())
roc_data = artifacts.get("roc_data", {})
cal_data = artifacts.get("cal_data", {})
test_sample = artifacts["test_sample"]


def build_feature_row(raw_inputs: dict) -> pd.DataFrame:
    cc = float(raw_inputs["displacement"])
    torque_nm = cc * 0.095
    power_bhp = cc * 0.072
    gross_weight = 1100.0 if cc <= 1000 else (1350.0 if cc <= 1500 else 1650.0)

    is_esc_int = 1 if str(raw_inputs["is_esc"]) == "Yes" else 0
    is_ba_int = 1 if str(raw_inputs["is_brake_assist"]) == "Yes" else 0
    safety_count = (
        (is_esc_int * 4)
        + (is_ba_int * 4)
        + int(raw_inputs["airbags"])
        + int(raw_inputs["ncap_rating"])
    )

    row = {
        "area_cluster": raw_inputs["area_cluster"],
        "segment": raw_inputs["segment"],
        "fuel_type": raw_inputs["fuel_type"],
        "is_esc": str(raw_inputs["is_esc"]),
        "is_brake_assist": str(raw_inputs["is_brake_assist"]),
        "policy_tenure": float(raw_inputs["policy_tenure"]),
        "age_of_car": float(raw_inputs["age_of_car"]),
        "age_of_policyholder": float(raw_inputs["age_of_policyholder"]),
        "population_density": float(raw_inputs["population_density"]),
        "displacement": cc,
        "airbags": int(raw_inputs["airbags"]),
        "ncap_rating": int(raw_inputs["ncap_rating"]),
        "torque_nm": torque_nm,
        "power_bhp": power_bhp,
        "power_to_weight": power_bhp / (gross_weight + 1.0),
        "torque_per_cc": torque_nm / (cc + 1.0),
        "driver_to_car_age_ratio": (float(raw_inputs["age_of_policyholder"]) * 100.0)
        / (float(raw_inputs["age_of_car"]) * 20.0 + 1.0),
        "tenure_x_density": float(raw_inputs["policy_tenure"])
        * np.log1p(float(raw_inputs["population_density"])),
        "safety_equipment_count": safety_count,
    }
    return pd.DataFrame([row])[features]


def run_verification_tool(policy_id: str, user_inputs: dict, claimed_ncb: int) -> dict:
    policy_id = policy_id.strip().upper()
    corrected_inputs = user_inputs.copy()

    if policy_id == "NEW" or policy_id == "":
        return {
            "status": "COLD_START",
            "badge": "First-Time Buyer (Cold Start - 0% Neutral NCB)",
            "verified_ncb": 0,
            "corrected_inputs": corrected_inputs,
            "discrepancies": [],
            "message": "New policyholder with zero prior history. Priced neutrally at 0% NCB using verified vehicle safety, age, and city traffic factors.",
        }

    match = registry_db[registry_db["policy_id"].astype(str).str.upper() == policy_id]
    if match.empty:
        return {
            "status": "COLD_START",
            "badge": "Policy ID Not Found - Treated as New Policyholder (0% NCB)",
            "verified_ncb": 0,
            "corrected_inputs": corrected_inputs,
            "discrepancies": [],
            "message": "No prior claim record found in IIB registry. Defaulted to 0% NCB neutral base rate.",
        }

    record = match.iloc[0]
    discrepancies = []

    reg_fuel = str(record["fuel_type"])
    reg_cc = int(record["displacement"])
    if str(user_inputs["fuel_type"]) != reg_fuel:
        discrepancies.append(
            f"Fuel mismatch (User: {user_inputs['fuel_type']} vs VAHAN: {reg_fuel})"
        )
        corrected_inputs["fuel_type"] = reg_fuel

    if int(float(user_inputs["displacement"])) != reg_cc:
        discrepancies.append(
            f"Engine cc mismatch (User: {user_inputs['displacement']}cc vs VAHAN: {reg_cc}cc)"
        )
        corrected_inputs["displacement"] = reg_cc
        corrected_inputs["segment"] = str(record["segment"])

    had_past_claim = int(record["is_claim"]) == 1
    verified_ncb = claimed_ncb
    if had_past_claim and claimed_ncb > 0:
        discrepancies.append(
            f"False NCB claim ({claimed_ncb}% claimed despite prior accident in IIB)"
        )
        verified_ncb = 0

    if discrepancies:
        return {
            "status": "FRAUD_ALERT",
            "badge": "REGISTRY MISMATCH ALERT: Auto-Corrected to Verified VAHAN/IIB Specs",
            "verified_ncb": verified_ncb,
            "corrected_inputs": corrected_inputs,
            "discrepancies": discrepancies,
            "message": "Discrepancies caught & overridden: " + "; ".join(discrepancies),
        }

    return {
        "status": "VERIFIED",
        "badge": "Verified via VAHAN & IIB Registry (Specs & Claim History Match)",
        "verified_ncb": verified_ncb,
        "corrected_inputs": corrected_inputs,
        "discrepancies": [],
        "message": f"Vehicle specs ({reg_fuel}, {reg_cc}cc) and {verified_ncb}% No-Claim Bonus verified cleanly.",
    }


def run_risk_and_conformal_tool(user_inputs: dict) -> dict:
    input_df = build_feature_row(user_inputs)
    X_enc = preprocessor.transform(input_df)
    risk_prob = float(champion_cal.predict_proba(X_enc)[0, 1])
    base_prob = float(baseline_model.predict_proba(X_enc)[0, 1])

    include_no_claim = risk_prob <= conformal_q90
    include_claim = (1.0 - risk_prob) <= conformal_q90

    conformal_set = []
    if include_no_claim:
        conformal_set.append("No Claim (0)")
    if include_claim:
        conformal_set.append("Claim (1)")
    if not conformal_set:
        conformal_set = ["Ambiguous Set"]

    is_flagged = len(conformal_set) != 1 or risk_prob > 0.14
    routing_status = (
        f"Escalated to Human Underwriter Review (Conformal Set: {conformal_set})"
        if is_flagged
        else "High Confidence - Instant Auto-Approval (Singleton Conformal Set)"
    )

    return {
        "risk_prob": risk_prob,
        "baseline_prob": base_prob,
        "conformal_set": conformal_set,
        "routing_status": routing_status,
        "is_flagged": is_flagged,
        "X_enc": X_enc,
    }


def apply_profit_and_elasticity_guardrail(
    user_inputs: dict, raw_quote: int, risk_prob: float, verified_ncb: int, is_fraud: bool
) -> dict:
    avg_claim_severity = 135000.0
    expected_loss = int(round(risk_prob * avg_claim_severity))
    min_viable_price = int(round(expected_loss * 1.15, -1))

    guardrail_adjustment = 0
    guardrail_reason = "Balanced (Within Actuarial & Retention Bounds)"

    if is_fraud:
        guardrail_adjustment = 1200
        guardrail_reason = (
            "Misrepresentation Surcharge (+INR 1,200 applied for registry discrepancy)"
        )
    elif raw_quote < min_viable_price:
        guardrail_adjustment = min_viable_price - raw_quote
        guardrail_reason = f"Actuarial Loss Floor Enforced (+INR {guardrail_adjustment:,} to cover expected loss of INR {expected_loss:,})"
    elif risk_prob < 0.055 and verified_ncb >= 20 and raw_quote > 7500:
        retention_cut = min(650, int((raw_quote - min_viable_price) * 0.25))
        if retention_cut >= 100:
            guardrail_adjustment = -retention_cut
            guardrail_reason = f"Price-Elasticity Retention Discount (-INR {retention_cut:,} to retain low-risk customer)"

    final_quote = max(3500, int(round(raw_quote + guardrail_adjustment, -1)))

    price_ratio = final_quote / 10500.0
    conversion_prob = float(
        np.clip(1.0 / (1.0 + np.exp(4.2 * (price_ratio - 1.08))), 0.15, 0.96)
    )

    return {
        "expected_loss": expected_loss,
        "min_viable_price": min_viable_price,
        "guardrail_adjustment": guardrail_adjustment,
        "guardrail_reason": guardrail_reason,
        "conversion_prob": round(conversion_prob * 100, 1),
        "final_quote": final_quote,
    }


def calculate_rupee_quote(
    user_inputs: dict,
    risk_prob: float,
    verified_ncb: int,
    voluntary_deductible: bool = False,
    is_fraud: bool = False,
) -> dict:
    cc = float(user_inputs["displacement"])
    base_rate = 7500 if cc <= 1000 else (10500 if cc <= 1500 else 14500)

    risk_multiplier = 0.75 + (risk_prob / 0.064) * 0.25
    risk_adjusted = base_rate * risk_multiplier

    safety_discount = 0
    if int(user_inputs["ncap_rating"]) >= 4:
        safety_discount += 650
    if int(user_inputs["airbags"]) >= 6:
        safety_discount += 550
    if str(user_inputs["is_esc"]) == "Yes":
        safety_discount += 400

    ncb_discount = int(risk_adjusted * (verified_ncb / 100.0))
    deductible_discount = 750 if voluntary_deductible else 0

    raw_quote = max(
        3500,
        int(
            round(
                risk_adjusted - safety_discount - ncb_discount - deductible_discount, -1
            )
        ),
    )
    guardrail = apply_profit_and_elasticity_guardrail(
        user_inputs, raw_quote, risk_prob, verified_ncb, is_fraud
    )

    return {
        "base_rate": base_rate,
        "risk_adjustment": int(round(risk_adjusted - base_rate)),
        "safety_discount": safety_discount,
        "ncb_discount": ncb_discount,
        "deductible_discount": deductible_discount,
        "guardrail_adjustment": guardrail["guardrail_adjustment"],
        "guardrail_reason": guardrail["guardrail_reason"],
        "expected_loss": guardrail["expected_loss"],
        "conversion_prob": guardrail["conversion_prob"],
        "final_quote": guardrail["final_quote"],
    }


def run_counterfactual_optimizer(
    user_inputs: dict,
    current_quote: int,
    verified_ncb: int,
    voluntary_deductible: bool,
    is_fraud: bool,
) -> list:
    candidate_perturbations = []

    if str(user_inputs["is_esc"]) != "Yes":
        mod = user_inputs.copy()
        mod["is_esc"] = "Yes"
        candidate_perturbations.append(
            ("Enable Electronic Stability Control (ESC)", mod, voluntary_deductible)
        )

    if int(user_inputs["airbags"]) < 6:
        mod = user_inputs.copy()
        mod["airbags"] = 6
        candidate_perturbations.append(
            ("Upgrade to 6-Airbag Safety Variant", mod, voluntary_deductible)
        )

    if int(user_inputs["ncap_rating"]) < 5:
        mod = user_inputs.copy()
        mod["ncap_rating"] = 5
        mod["is_brake_assist"] = "Yes"
        candidate_perturbations.append(
            ("Select 5-Star Global NCAP Rated Model", mod, voluntary_deductible)
        )

    if not voluntary_deductible:
        candidate_perturbations.append(
            ("Opt for INR 2,500 Voluntary Deductible", user_inputs.copy(), True)
        )

    real_counterfactuals = []
    for label, mod_inputs, mod_ded in candidate_perturbations:
        mod_risk = run_risk_and_conformal_tool(mod_inputs)["risk_prob"]
        mod_quote = calculate_rupee_quote(
            mod_inputs, mod_risk, verified_ncb, mod_ded, is_fraud
        )["final_quote"]
        savings = current_quote - mod_quote
        if savings > 0:
            real_counterfactuals.append(
                {
                    "action": label,
                    "new_risk_pct": round(mod_risk * 100, 2),
                    "new_quote": mod_quote,
                    "savings": savings,
                }
            )

    real_counterfactuals.sort(key=lambda x: x["savings"], reverse=True)
    return real_counterfactuals[:3]


def run_quote_and_advisor_tool(
    user_inputs: dict,
    risk_result: dict,
    verified_ncb: int,
    voluntary_deductible: bool = False,
    is_fraud: bool = False,
) -> dict:
    quote_info = calculate_rupee_quote(
        user_inputs,
        risk_result["risk_prob"],
        verified_ncb,
        voluntary_deductible,
        is_fraud,
    )

    shap_vals = explainer.shap_values(risk_result["X_enc"])
    if isinstance(shap_vals, list):
        sv = shap_vals[1][0]
    else:
        sv_arr = np.asarray(shap_vals)
        sv = sv_arr[0, :, 1] if sv_arr.ndim == 3 else sv_arr[0]

    readable_names = {
        "area_cluster": "City / Area Zone",
        "segment": "Car Segment",
        "fuel_type": "Fuel Type",
        "is_esc": "Electronic Stability (ESC)",
        "is_brake_assist": "Brake Assist",
        "policy_tenure": "Policy Tenure",
        "age_of_car": "Vehicle Age",
        "age_of_policyholder": "Driver Age",
        "population_density": "Traffic Density",
        "displacement": "Engine Power (cc)",
        "airbags": "Airbag Count",
        "ncap_rating": "NCAP Safety Rating",
        "torque_nm": "Engine Torque (Nm)",
        "power_bhp": "Engine Power (BHP)",
        "power_to_weight": "Power-to-Weight Ratio",
        "torque_per_cc": "Torque Efficiency",
        "driver_to_car_age_ratio": "Driver-to-Car Age Ratio",
        "tenure_x_density": "Exposure x Traffic Density",
        "safety_equipment_count": "Active Safety Equipment Score",
    }

    total_abs = np.sum(np.abs(sv)) + 1e-6
    scale_factor = max(1200, abs(quote_info["risk_adjustment"]) + 1500)
    shap_receipt = {}
    for feat, val in zip(features, sv):
        rupee_impact = int(round((float(val) / total_abs) * scale_factor))
        if abs(rupee_impact) >= 60:
            shap_receipt[readable_names.get(feat, feat)] = rupee_impact

    cf_list = run_counterfactual_optimizer(
        user_inputs,
        quote_info["final_quote"],
        verified_ncb,
        voluntary_deductible,
        is_fraud,
    )
    savings_tips = [
        f"{c['action']} -> Recalculated Risk: {c['new_risk_pct']}% | New Quote: INR {c['new_quote']:,} (Saves INR {c['savings']:,})"
        for c in cf_list
    ]
    if not savings_tips:
        savings_tips = [
            "Maximum safety and deductible optimizations are already active on this profile."
        ]

    return {
        "quote_info": quote_info,
        "shap_receipt": shap_receipt,
        "counterfactuals": cf_list,
        "savings_tips": savings_tips,
    }


def run_agentic_pipeline(
    policy_id: str,
    user_inputs: dict,
    claimed_ncb: int,
    voluntary_deductible: bool,
    api_key: str = "",
) -> dict:
    from typing import TypedDict
    from langgraph.graph import END, StateGraph

    class UnderwritingState(TypedDict):
        trace: list
        active_inputs: dict
        verify_res: dict
        risk_res: dict
        advisor_res: dict
        agent_narrative: str

    def node_verification_agent(state: UnderwritingState):
        t0 = time.perf_counter()
        res = run_verification_tool(policy_id, user_inputs, claimed_ncb)
        ms = round((time.perf_counter() - t0) * 1000, 1)
        state["verify_res"] = res
        state["active_inputs"] = res["corrected_inputs"]
        state["trace"].append(
            f"[Agent 1 - VAHAN/IIB Verifier | {ms}ms] Status: {res['status']} | Verified NCB: {res['verified_ncb']}%"
        )
        return state

    def route_after_verification(state: UnderwritingState) -> str:
        return (
            "fraud_risk"
            if state["verify_res"]["status"] == "FRAUD_ALERT"
            else "standard_risk"
        )

    def node_fraud_risk_agent(state: UnderwritingState):
        t0 = time.perf_counter()
        res = run_risk_and_conformal_tool(state["active_inputs"])
        res["is_flagged"] = True
        res["routing_status"] = (
            "Mandatory Fraud & Underwriter Escalation (Registry Mismatch)"
        )
        ms = round((time.perf_counter() - t0) * 1000, 1)
        state["risk_res"] = res
        state["trace"].append(
            f"[Branch: Fraud Escalation -> Agent 2 | {ms}ms] Re-scored on verified VAHAN specs | Risk: {res['risk_prob']*100:.2f}%"
        )
        return state

    def node_standard_risk_agent(state: UnderwritingState):
        t0 = time.perf_counter()
        res = run_risk_and_conformal_tool(state["active_inputs"])
        ms = round((time.perf_counter() - t0) * 1000, 1)
        state["risk_res"] = res
        state["trace"].append(
            f"[Branch: Standard Underwriting -> Agent 2 ({champion_name}) | {ms}ms] Risk: {res['risk_prob']*100:.2f}% | Conformal Set: {res['conformal_set']}"
        )
        return state

    def node_pricing_guardrail_agent(state: UnderwritingState):
        t0 = time.perf_counter()
        is_fraud = state["verify_res"]["status"] == "FRAUD_ALERT"
        res = run_quote_and_advisor_tool(
            state["active_inputs"],
            state["risk_res"],
            state["verify_res"]["verified_ncb"],
            voluntary_deductible,
            is_fraud=is_fraud,
        )
        ms = round((time.perf_counter() - t0) * 1000, 1)
        state["advisor_res"] = res
        q = res["quote_info"]
        state["trace"].append(
            f"[Agent 3 & Layer 3 Guardrail | {ms}ms] Quote: INR {q['final_quote']:,} | Expected Loss: INR {q['expected_loss']:,} | Est. Retention: {q['conversion_prob']}%"
        )
        return state

    def node_llm_synthesizer(state: UnderwritingState):
        q = state["advisor_res"]["quote_info"]
        v = state["verify_res"]
        r = state["risk_res"]
        top_tip = state["advisor_res"]["savings_tips"][0]
        if api_key and api_key.strip():
            try:
                from langchain_google_genai import ChatGoogleGenerativeAI

                t0 = time.perf_counter()
                llm = ChatGoogleGenerativeAI(
                    model="gemini-2.5-flash",
                    google_api_key=api_key.strip(),
                    temperature=0.2,
                )
                prompt = (
                    f"You are an Indian motor insurance underwriting advisor. Write a crisp 3-sentence summary:\n"
                    f"- Verification: {v['badge']} ({v['message']})\n"
                    f"- {champion_name} Risk: {r['risk_prob']*100:.2f}% | Status: {r['routing_status']}\n"
                    f"- Final Quote: INR {q['final_quote']:,} | Guardrail: {q['guardrail_reason']}\n"
                    f"- Top Savings Path: {top_tip}"
                )
                reply = llm.invoke(prompt).content
                ms = round((time.perf_counter() - t0) * 1000, 1)
                state["agent_narrative"] = reply
                state["trace"].append(
                    f"[Agent 4 - Gemini LLM Underwriting Advisor | {ms}ms] Synthesized personalized briefing."
                )
                return state
            except Exception as e:
                state["trace"].append(
                    f"[Agent 4 - Deterministic Fallback] LLM skipped ({str(e)[:35]}); used rule synthesizer."
                )

        state["agent_narrative"] = (
            f"Underwriting complete ({champion_name}): {v['badge']}. Verified claim risk is {r['risk_prob']*100:.2f}% "
            f"(Expected Claim Loss: INR {q['expected_loss']:,}), yielding an annual quote of INR {q['final_quote']:,} "
            f"[{q['guardrail_reason']}]. Top action: {top_tip}"
        )
        state["trace"].append(
            "[Agent 4 - Policy Synthesizer] Generated structured underwriting summary."
        )
        return state

    workflow = StateGraph(UnderwritingState)
    workflow.add_node("verify", node_verification_agent)
    workflow.add_node("fraud_risk", node_fraud_risk_agent)
    workflow.add_node("standard_risk", node_standard_risk_agent)
    workflow.add_node("price_and_advise", node_pricing_guardrail_agent)
    workflow.add_node("synthesize", node_llm_synthesizer)
    workflow.set_entry_point("verify")
    workflow.add_conditional_edges(
        "verify",
        route_after_verification,
        {
            "fraud_risk": "fraud_risk",
            "standard_risk": "standard_risk",
        },
    )
    workflow.add_edge("fraud_risk", "price_and_advise")
    workflow.add_edge("standard_risk", "price_and_advise")
    workflow.add_edge("price_and_advise", "synthesize")
    workflow.add_edge("synthesize", END)
    app_graph = workflow.compile()

    return app_graph.invoke(
        {
            "trace": [],
            "active_inputs": user_inputs,
            "verify_res": {},
            "risk_res": {},
            "advisor_res": {},
            "agent_narrative": "",
        }
    )


def agent_4_portfolio_simulator(
    monsoon_surge_pct: int = 0, inflation_pct: int = 0
) -> dict:
    df_sim = test_sample.copy()
    X_sim = df_sim[features].copy()
    for col in ["is_esc", "is_brake_assist"]:
        X_sim[col] = X_sim[col].astype(str)

    X_enc = preprocessor.transform(X_sim)
    probs = champion_cal.predict_proba(X_enc)[:, 1]
    df_sim["pred_prob"] = probs

    base_claim_cost = 135000 * (1 + inflation_pct / 100.0)
    effective_claim_rate = np.minimum(
        1.0, df_sim["is_claim"] * (1 + monsoon_surge_pct / 100.0)
    )

    flat_price = 10500
    flat_retained = np.where(df_sim["pred_prob"] < 0.06, 0.30, 0.95)
    flat_revenue = np.sum(flat_price * flat_retained)
    flat_claims = np.sum(effective_claim_rate * base_claim_cost * flat_retained)
    flat_profit = flat_revenue - flat_claims

    ai_prices = 7500 + (df_sim["pred_prob"] / 0.064) * 3200
    ai_retained = np.where(df_sim["pred_prob"] < 0.06, 0.92, 0.65)
    ai_revenue = np.sum(ai_prices * ai_retained)
    ai_claims = np.sum(effective_claim_rate * base_claim_cost * ai_retained)
    ai_profit = ai_revenue - ai_claims

    df_sim["ai_quote"] = ai_prices
    fairness_df = df_sim.groupby("fuel_type", as_index=False).agg(
        Policies=("is_claim", "count"),
        Actual_Claim_Rate=("is_claim", "mean"),
        Avg_AI_Quote_INR=("ai_quote", "mean"),
    )
    fairness_df["Actual_Claim_Rate"] = (fairness_df["Actual_Claim_Rate"] * 100).round(2)
    fairness_df["Avg_AI_Quote_INR"] = (
        fairness_df["Avg_AI_Quote_INR"].round(0).astype(int)
    )

    return {
        "flat_profit": int(flat_profit),
        "ai_profit": int(ai_profit),
        "profit_gain": int(ai_profit - flat_profit),
        "flat_retention_pct": round(float(np.mean(flat_retained) * 100), 1),
        "ai_retention_pct": round(float(np.mean(ai_retained) * 100), 1),
        "fairness_df": fairness_df,
    }


