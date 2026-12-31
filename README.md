# Smart Risk-Based Motor Insurance Pricing & Explainability Engine

An end-to-end **Conditional Multi-Agent Motor Insurance Underwriting & Dynamic Pricing System** built with **LangGraph**, **Calibrated XGBoost/LightGBM**, **Inductive Split Conformal Prediction**, **TreeSHAP**, and **Model-Driven Counterfactual Search** on **58,592 Indian motor policies**.

## Architecture & Key Capabilities
1. **Agent 1 — VAHAN & IIB Registry Verification & Cold-Start Handler:** Cross-checks vehicle specs (`fuel_type`, `displacement`) and past-claim status (`is_claim`) against registry records to catch misrepresentation, override false No-Claim Bonus (NCB) claims, and price first-time buyers (`NEW`) neutrally at 0% NCB.
2. **Agent 2 — Calibrated Ensemble Risk & Split Conformal Routing:** Benchmarks Logistic Regression (`0.5912` ROC-AUC), Tuned LightGBM (`0.6533` ROC-AUC), and Sigmoid-Calibrated **XGBoost (`0.6564` ROC-AUC, `0.1078` PR-AUC, `0.0588` Brier Score)** across 19 raw and domain-engineered features, routing ambiguous Conformal Prediction sets for human underwriter review.
3. **Agent 3 & Layer 3 Guardrail — Prescriptive XAI & Profit/Elasticity Optimizer:** Enforces actuarial expected-loss floors and price-elasticity retention adjustments per quote, generates itemized **TreeSHAP** Rupee (`INR`) receipts, runs **Counterfactual Search** to compute exact model-driven savings paths, and exports official PDF receipts.
4. **Portfolio Stress-Test & Actuarial Diagnostics:** Simulates competitive market profit and customer retention under monsoon claim surges and spare-parts inflation alongside reliability calibration curves and global SHAP feature importance.

## Local Setup & Execution
```bash
pip install -r requirements.txt
python train_pipeline.py
streamlit run app.py
```
