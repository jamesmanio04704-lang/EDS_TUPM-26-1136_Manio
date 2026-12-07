# AIM-03: PMSM Thermal Overload Analytics & Authenticated Telemetry Web App

**Author:** James Bulilan Manio (`TUPM-26-1136`)  
**Course:** Computer Programming 1 — Final Project  
**Assigned Topic ID:** `AIM-03` (Pillar 6: AI and Predictive Maintenance — Thermal Overload Prediction)

## Overview
This repository contains an end-to-end Python data analytics pipeline and role-protected Flask web application designed to profile thermal overload behavior in Permanent Magnet Synchronous Motors (PMSMs). Using the Paderborn University Electric Motor Temperature dataset, the system isolates measurement session `profile_id == 20` (`elapsed_seconds >= 300.0 s`), flags thermal anomalies via the $1.5 \times \text{IQR}$ rule, computes sample dispersion metrics (`NumPy ddof=1`), and serves 3 static PNG visualizations and 2 playable HTML/JS animations exclusively behind Flask-Login session authentication.

## Repository Structure
```text
EDS_TUPM-26-1136_Manio/
├── app.py                      # Main Flask application & protected routes
├── models.py               # SQLAlchemy User model with Werkzeug password hashing
├── forms.py                # Flask-WTF validated Registration, Login & CSRF forms
├── requirements.txt        # Pinned Python dependencies
├── analysis/
│   ├── __init__.py
│   ├── pipeline.py         # 5-stage NumPy/Pandas/SciPy data processing engine
│   └── visualizer.py       # Static Matplotlib PNG & interactive Plotly/JSHTML generator
├── data/
│   └── cleaned_motor_subset.csv  # Pre-cleaned 43,371-row subset (ready to run)
├── outputs/
│   ├── static/             # 3 static PNG figures
│   ├── animations/         # 2 playable HTML animations
│   └── tables/             # analysis_summary.json
├── static/
│   └── css/style.css       # Responsive industrial UI & CSS keyframe animations
└── templates/              # Jinja2 HTML templates