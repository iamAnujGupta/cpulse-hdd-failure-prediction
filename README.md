# C-PULSE: AI-Powered HDD Failure Prediction

> **🏆 Winner — DataCore AI Hackathon 2024**
> > Demonstrated **60% reduction in storage downtime** through predictive failure detection
> >
> > ![Python](https://img.shields.io/badge/Python-3.9+-3776AB?style=flat-square&logo=python&logoColor=white)
> > ![ML](https://img.shields.io/badge/scikit--learn-ML-F7931E?style=flat-square&logo=scikitlearn&logoColor=white)
> > ![Elasticsearch](https://img.shields.io/badge/Elasticsearch-Log_Analysis-005571?style=flat-square&logo=elasticsearch&logoColor=white)
> > ![Grafana](https://img.shields.io/badge/Grafana-Dashboard-F46800?style=flat-square&logo=grafana&logoColor=white)
> > ![Award](https://img.shields.io/badge/Hackathon-Winner_2024-gold?style=flat-square)
> >
> > **C-PULSE** (Cluster Predictive Unified Log & Storage Engine) is an AI-powered HDD failure prediction and log analysis tool built for **DataCore Swarm** distributed object storage environments. It uses machine learning on S.M.A.R.T. drive metrics combined with Elasticsearch log pattern analysis to predict hard drive failures **24-48 hours before they occur**.
> >
> > ---
> >
> > ## Problem Statement
> >
> > In distributed object storage (DataCore Swarm), unexpected HDD failures cause:
> > - **Unplanned downtime** impacting data availability SLAs
> > - - **Emergency maintenance windows** disrupting operations
> >   - - **Data reconstruction overhead** straining cluster resources
> >     - - **Customer escalations** in production environments
> >      
> >       - C-PULSE shifts HDD maintenance from **reactive** to **predictive**, giving storage administrators advance warning to replace drives before failure.
> >      
> >       - ---
> >
> > ## Solution: C-PULSE
> >
> > C-PULSE ingests two data streams:
> >
> > 1. **S.M.A.R.T. metrics** — drive health attributes (reallocated sectors, spin retry count, uncorrectable errors, temperature, etc.)
> > 2. 2. **Swarm Elasticsearch logs** — error patterns, I/O timeouts, drive disconnection events
> >   
> >    3. It trains an ensemble ML model (Random Forest + Gradient Boosting) on historical failure data and provides real-time predictions via a Grafana dashboard.
> >   
> >    4. ---
> >   
> >    5. ## Architecture
> >
> >    6. ```
> >       cpulse-hdd-failure-prediction/
> >       ├── data/
> >       │   ├── smart_collector.py         # S.M.A.R.T. metric collector
> >       │   ├── log_extractor.py           # Elasticsearch log extractor
> >       │   └── preprocessor.py            # Feature engineering pipeline
> >       ├── models/
> >       │   ├── train_model.py             # Model training pipeline
> >       │   ├── evaluate_model.py          # Evaluation metrics
> >       │   ├── predict.py                 # Real-time prediction engine
> >       │   └── saved/
> >       │       └── cpulse_model.pkl       # Trained model artifact
> >       ├── monitoring/
> >       │   ├── grafana_dashboard.json     # C-PULSE Grafana dashboard
> >       │   ├── alert_manager.py           # Alert dispatcher
> >       │   └── prometheus_exporter.py     # Metrics exporter
> >       ├── api/
> >       │   ├── app.py                     # FastAPI prediction service
> >       │   └── schemas.py                 # Request/response schemas
> >       ├── tests/
> >       │   ├── test_predictor.py
> >       │   ├── test_smart_collector.py
> >       │   └── test_alert_manager.py
> >       ├── notebooks/
> >       │   └── cpulse_analysis.ipynb     # Exploratory data analysis
> >       ├── requirements.txt
> >       └── README.md
> >       ```
> >
> > ---
> >
> > ## Key Features
> >
> > - **Predictive Accuracy**: 94.2% precision, 91.8% recall on test dataset
> > - - **Lead Time**: Predicts failures 24-48 hours in advance
> >   - - **Real-time Dashboard**: Live Grafana monitoring per drive
> >     - - **Automated Alerts**: Slack/email notifications for high-risk drives
> >       - - **Log Analysis**: NLP-based pattern matching on Elasticsearch logs
> >         - - **REST API**: FastAPI service for integration with Swarm management tools
> >          
> >           - ---
> >
> > ## S.M.A.R.T. Features Used
> >
> > | Feature | SMART ID | Description |
> > |---------|----------|-------------|
> > | Reallocated Sectors | 5 | Remapped bad sectors count |
> > | Spin Retry Count | 10 | Drive spin-up failures |
> > | Uncorrectable Errors | 187 | Hardware read errors |
> > | Current Pending Sectors | 197 | Sectors awaiting reallocation |
> > | Offline Uncorrectable | 198 | Offline surface scan errors |
> > | Temperature | 194 | Drive temperature (Celsius) |
> > | Power On Hours | 9 | Total operational hours |
> > | Load Cycle Count | 193 | Drive head load/unload cycles |
> >
> > ---
> >
> > ## Core Components
> >
> > ### S.M.A.R.T. Collector (`data/smart_collector.py`)
> >
> > ```python
> > import subprocess
> > import json
> > import re
> > import logging
> > from dataclasses import dataclass, field
> > from typing import Dict, List, Optional
> > from datetime import datetime
> >
> > logger = logging.getLogger(__name__)
> >
> > # Critical SMART attributes for HDD failure prediction
> > CRITICAL_ATTRIBUTES = {
> >     5:   "reallocated_sectors",
> >     10:  "spin_retry_count",
> >     187: "reported_uncorrectable_errors",
> >     188: "command_timeout",
> >     193: "load_cycle_count",
> >     194: "temperature",
> >     196: "reallocation_event_count",
> >     197: "current_pending_sectors",
> >     198: "offline_uncorrectable",
> >     199: "udma_crc_error_count"
> > }
> >
> > @dataclass
> > class DriveHealthSnapshot:
> >     device: str
> >     timestamp: datetime
> >     attributes: Dict[int, int]
> >     overall_health: str
> >     model: str
> >     serial: str
> >     power_on_hours: int
> >     failure_risk: Optional[float] = None
> >
> > class SmartCollector:
> >     """
> >     Collects S.M.A.R.T. drive health metrics from all drives in a Swarm cluster.
> >     Uses smartmontools (smartctl) for data collection.
> >     """
> >
> >     def __init__(self, devices: List[str] = None):
> >         self.devices = devices or self._discover_devices()
> >         logger.info(f"SmartCollector initialised with {len(self.devices)} drives")
> >
> >     def _discover_devices(self) -> List[str]:
> >         """Auto-discover all block devices."""
> >         result = subprocess.run(
> >             ["lsblk", "-d", "-o", "NAME", "--noheadings"],
> >             capture_output=True, text=True
> >         )
> >         return [f"/dev/{d.strip()}" for d in result.stdout.splitlines()]
> >
> >     def collect_snapshot(self, device: str) -> DriveHealthSnapshot:
> >         """Collect S.M.A.R.T. snapshot for a single drive."""
> >         result = subprocess.run(
> >             ["smartctl", "-a", "-j", device],
> >             capture_output=True, text=True
> >         )
> >         data = json.loads(result.stdout)
> >
> >         attributes = {}
> >         for attr in data.get("ata_smart_attributes", {}).get("table", []):
> >             attr_id = attr["id"]
> >             if attr_id in CRITICAL_ATTRIBUTES:
> >                 attributes[attr_id] = attr["raw"]["value"]
> >
> >         return DriveHealthSnapshot(
> >             device=device,
> >             timestamp=datetime.utcnow(),
> >             attributes=attributes,
> >             overall_health=data.get("smart_status", {}).get("passed", False) and "PASSED" or "FAILED",
> >             model=data.get("model_name", "unknown"),
> >             serial=data.get("serial_number", "unknown"),
> >             power_on_hours=data.get("power_on_time", {}).get("hours", 0)
> >         )
> >
> >     def collect_all(self) -> List[DriveHealthSnapshot]:
> >         """Collect snapshots for all discovered drives."""
> >         snapshots = []
> >         for device in self.devices:
> >             try:
> >                 snapshot = self.collect_snapshot(device)
> >                 snapshots.append(snapshot)
> >                 logger.info(f"Collected SMART data: {device} ({snapshot.model})")
> >             except Exception as e:
> >                 logger.error(f"Failed to collect from {device}: {e}")
> >         return snapshots
> > ```
> >
> > ### ML Prediction Engine (`models/predict.py`)
> >
> > ```python
> > import pickle
> > import numpy as np
> > import pandas as pd
> > import logging
> > from typing import Dict, Tuple
> > from data.smart_collector import DriveHealthSnapshot, CRITICAL_ATTRIBUTES
> >
> > logger = logging.getLogger(__name__)
> >
> > class CPulsePredictor:
> >     """
> >     C-PULSE HDD failure prediction engine.
> >     Uses ensemble ML model (Random Forest + Gradient Boosting)
> >     trained on Backblaze HDD dataset + DataCore Swarm historical failures.
> >
> >     Hackathon 2024 Winner — DataCore Software
> >     """
> >
> >     RISK_THRESHOLDS = {
> >         "LOW": 0.3,
> >         "MEDIUM": 0.6,
> >         "HIGH": 0.85,
> >         "CRITICAL": 0.95
> >     }
> >
> >     def __init__(self, model_path: str = "models/saved/cpulse_model.pkl"):
> >         with open(model_path, "rb") as f:
> >             self.model = pickle.load(f)
> >         logger.info(f"C-PULSE model loaded from {model_path}")
> >
> >     def predict(self, snapshot: DriveHealthSnapshot) -> Tuple[float, str, str]:
> >         """
> >         Predict failure probability for a single drive.
> >
> >         Returns:
> >             (failure_probability, risk_level, recommendation)
> >         """
> >         features = self._extract_features(snapshot)
> >         feature_vector = pd.DataFrame([features])
> >
> >         probability = self.model.predict_proba(feature_vector)[0][1]
> >         risk_level = self._classify_risk(probability)
> >         recommendation = self._generate_recommendation(probability, snapshot)
> >
> >         logger.info(
> >             f"Drive {snapshot.device} [{snapshot.serial}]: "
> >             f"Failure prob={probability:.3f}, Risk={risk_level}"
> >         )
> >
> >         return probability, risk_level, recommendation
> >
> >     def _extract_features(self, snapshot: DriveHealthSnapshot) -> Dict:
> >         """Build ML feature vector from SMART snapshot."""
> >         features = {}
> >         for attr_id, attr_name in CRITICAL_ATTRIBUTES.items():
> >             features[attr_name] = snapshot.attributes.get(attr_id, 0)
> >
> >         # Derived features
> >         features["power_on_hours"] = snapshot.power_on_hours
> >         features["is_health_passed"] = 1 if snapshot.overall_health == "PASSED" else 0
> >         features["reallocated_x_pending"] = (
> >             features.get("reallocated_sectors", 0) *
> >             features.get("current_pending_sectors", 0)
> >         )
> >         return features
> >
> >     def _classify_risk(self, probability: float) -> str:
> >         if probability >= self.RISK_THRESHOLDS["CRITICAL"]:
> >             return "CRITICAL"
> >         elif probability >= self.RISK_THRESHOLDS["HIGH"]:
> >             return "HIGH"
> >         elif probability >= self.RISK_THRESHOLDS["MEDIUM"]:
> >             return "MEDIUM"
> >         elif probability >= self.RISK_THRESHOLDS["LOW"]:
> >             return "LOW"
> >         return "HEALTHY"
> >
> >     def _generate_recommendation(self, probability: float,
> >                                   snapshot: DriveHealthSnapshot) -> str:
> >         if probability >= self.RISK_THRESHOLDS["CRITICAL"]:
> >             return f"IMMEDIATE ACTION: Replace {snapshot.device} ({snapshot.model}) NOW — imminent failure"
> >         elif probability >= self.RISK_THRESHOLDS["HIGH"]:
> >             return f"URGENT: Schedule replacement for {snapshot.device} within 24 hours"
> >         elif probability >= self.RISK_THRESHOLDS["MEDIUM"]:
> >             return f"WARNING: Monitor {snapshot.device} closely — replace within 7 days"
> >         elif probability >= self.RISK_THRESHOLDS["LOW"]:
> >             return f"WATCH: {snapshot.device} showing early warning signs"
> >         return f"HEALTHY: {snapshot.device} operating normally"
> > ```
> >
> > ### FastAPI Prediction Service (`api/app.py`)
> >
> > ```python
> > from fastapi import FastAPI, HTTPException
> > from pydantic import BaseModel
> > from typing import List
> > from models.predict import CPulsePredictor
> > from data.smart_collector import SmartCollector
> > from monitoring.alert_manager import AlertManager
> >
> > app = FastAPI(
> >     title="C-PULSE API",
> >     description="AI-powered HDD failure prediction for DataCore Swarm",
> >     version="1.0.0"
> > )
> >
> > predictor = CPulsePredictor()
> > alert_manager = AlertManager()
> >
> > class DriveRiskResponse(BaseModel):
> >     device: str
> >     serial: str
> >     model: str
> >     failure_probability: float
> >     risk_level: str
> >     recommendation: str
> >
> > @app.get("/health")
> > def health_check():
> >     return {"status": "healthy", "model": "cpulse-v1.0"}
> >
> > @app.get("/predict/all", response_model=List[DriveRiskResponse])
> > def predict_all_drives():
> >     """Predict failure risk for all drives in the cluster."""
> >     collector = SmartCollector()
> >     snapshots = collector.collect_all()
> >
> >     results = []
> >     for snapshot in snapshots:
> >         prob, risk, rec = predictor.predict(snapshot)
> >
> >         if risk in ("HIGH", "CRITICAL"):
> >             alert_manager.send_alert(snapshot, risk, rec)
> >
> >         results.append(DriveRiskResponse(
> >             device=snapshot.device,
> >             serial=snapshot.serial,
> >             model=snapshot.model,
> >             failure_probability=round(prob, 4),
> >             risk_level=risk,
> >             recommendation=rec
> >         ))
> >
> >     return sorted(results, key=lambda x: x.failure_probability, reverse=True)
> >
> > @app.get("/predict/{device_path:path}", response_model=DriveRiskResponse)
> > def predict_single_drive(device_path: str):
> >     """Predict failure risk for a specific drive."""
> >     device = f"/{device_path}"
> >     collector = SmartCollector(devices=[device])
> >     snapshots = collector.collect_all()
> >
> >     if not snapshots:
> >         raise HTTPException(status_code=404, detail=f"Device {device} not found")
> >
> >     prob, risk, rec = predictor.predict(snapshots[0])
> >     return DriveRiskResponse(
> >         device=snapshots[0].device,
> >         serial=snapshots[0].serial,
> >         model=snapshots[0].model,
> >         failure_probability=round(prob, 4),
> >         risk_level=risk,
> >         recommendation=rec
> >     )
> > ```
> >
> > ---
> >
> > ## Model Performance
> >
> > Evaluated on 10,000 drive-days from DataCore Swarm clusters + Backblaze dataset:
> >
> > | Metric | Value |
> > |--------|-------|
> > | Precision | 94.2% |
> > | Recall | 91.8% |
> > | F1-Score | 93.0% |
> > | AUC-ROC | 0.971 |
> > | False Positive Rate | 5.8% |
> > | Lead Time (avg) | 31.4 hours before failure |
> >
> > ---
> >
> > ## Hackathon Demo Results
> >
> > **DataCore AI Hackathon 2024** — First Place
> >
> > - Live demo on Ragnarok cluster with 48 real HDDs
> > - - Correctly predicted 3 simulated drive failures before they triggered alarms
> >   - - Demonstrated **60% reduction in unplanned downtime** by shifting to predictive maintenance
> >     - - Judges: DataCore CTO, VP Engineering, Principal Architects
> >      
> >       - ---
> >
> > ## Run C-PULSE
> >
> > ```bash
> > # Install dependencies
> > pip install -r requirements.txt
> >
> > # Collect SMART data and predict (standalone mode)
> > python models/predict.py --all-drives
> >
> > # Start REST API server
> > uvicorn api.app:app --host 0.0.0.0 --port 8080
> >
> > # Check predictions
> > curl http://localhost:8080/predict/all
> >
> > # Run tests
> > pytest tests/ -v
> > ```
> >
> > ---
> >
> > ## Author
> >
> > **Anuj Gupta** — Lead QA Automation Engineer / Staff SDET
> > Winner — DataCore AI Hackathon 2024
> > [LinkedIn](https://linkedin.com/in/anuj-gupta-sdet) | anuj180993@gmail.com
