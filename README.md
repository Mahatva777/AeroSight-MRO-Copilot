# AeroSight MRO Copilot

**AeroSight Edge AI Secure MRO Copilot** is an intelligent, explainable decision support system built for aircraft Maintenance, Repair, and Overhaul (MRO). 

This project was built as a proof-of-concept (PoC) for a hackathon, integrating predictive machine learning with verifiable rule-based trust scoring to ensure zero compromises on aviation safety.

## 🌟 Key Features

The Copilot is built on four core pillars:

1. **Predictive Maintenance (ML Model):**
   - Uses a **RandomForestRegressor** to predict the **Remaining Useful Life (RUL)** of turbofan engines based on live sensor telemetry.
   - Trained on the **NASA C-MAPSS (FD001)** dataset, featuring rolling-window feature engineering to capture degradation trends.
   
2. **Maintenance Record Trust Scoring:**
   - A rule-based engine that evaluates historical maintenance JSON logs.
   - Flags critical documentation gaps such as missing part serial numbers, missing inspector sign-offs, and overdue inspections, calculating a unified **Trust Score**.

3. **RAG-based Manual Retrieval:**
   - Uses TF-IDF and Cosine Similarity to chunk and search maintenance manuals.
   - When a trust issue is flagged (e.g., "Missing Part Lineage"), the system automatically surfaces the exact Standard Operating Procedure (SOP) rule that was broken.

4. **Explainable Decision Engine & Dashboard:**
   - A robust logic matrix that combines the ML Prediction (RUL) and the Trust Score.
   - Outputs a definitive recommendation (e.g., *"Hold release, request supervisor verification"*).
   - Wrapped in an interactive **Streamlit Dashboard** that provides full regulatory transparency through a complete, unalterable JSON Audit Trail.

## 🛠️ Project Structure

```text
AeroSight/
├── data/
│   ├── manuals/
│   │   └── engine_maintenance_manual.md  # Mock SOP manual for RAG retrieval
│   ├── maintenance_logs.json             # Mock historical maintenance records
│   └── demo_unit.json                    # Sensor history & predictions for the live demo unit
├── models/
│   ├── rul_model.pkl                     # Trained RandomForest model
│   └── feature_list.json                 # Metadata & dropped/active sensor tracking
├── outputs/
│   ├── rul_degradation_plot.png          # Visual degradation curve
│   └── demo_script.txt                   # Spoken narration script for the demo
├── src/
│   ├── train_rul_model.py                # End-to-end ML training pipeline
│   ├── predict.py                        # RUL prediction inference API
│   ├── trust_check.py                    # Rule-based trust scoring logic
│   ├── retrieval.py                      # TF-IDF RAG manual retrieval
│   └── decision_engine.py                # Final matrix combining RUL + Trust + RAG
└── app.py                                # Streamlit dashboard interface
```

## 🚀 How to Run Locally

### Prerequisites
- Python 3.9+
- `pip install scikit-learn pandas numpy matplotlib joblib streamlit xgboost`

### 1. Model Training (Optional)
If you wish to re-train the model, ensure the raw NASA C-MAPSS files (`train_FD001.txt`, `test_FD001.txt`, `RUL_FD001.txt`) are in the `data/` directory.
```bash
python3 src/train_rul_model.py
```

### 2. Launching the Dashboard
Run the Streamlit application to view the decision engine in action.
```bash
streamlit run app.py
```

## 🧠 Why this matters
Traditional ML predictive maintenance models often operate as "black boxes"—they might say an engine is healthy, but they don't check if the engine has uncertified rogue parts installed. 
AeroSight solves this by cross-referencing **physical sensor health** with **documentation integrity**, ensuring that mechanics only clear engines that are both mechanically sound *and* legally airworthy.
