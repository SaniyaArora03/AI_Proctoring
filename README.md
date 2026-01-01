🧠 Adaptive & Explainable AI Proctoring System

Using Personalized Behavioral Baselines & Multi-Modal Anomaly Detection

📌 Project Overview

Online examinations have become widespread, but existing AI proctoring solutions often suffer from high false positives, rigid rule-based detection, and lack of explainability, leading to unfair candidate flagging.

This project presents an Adaptive AI Proctoring System that learns a personalized behavioral baseline for each candidate and detects sustained anomalous behavior over time using unsupervised machine learning.
Instead of reacting to isolated events, the system evaluates behavioral patterns and uses multi-modal signal fusion to make reliable, explainable decisions.
🎯 Purpose of the Project

The primary goals of this system are:

Reduce false cheating alerts

Adapt to individual behavioral differences

Detect cheating patterns, not momentary actions

Provide human-readable evidence for exam reviewers

Demonstrate real-world AI system design, not just model training

This project is designed to reflect how production-level proctoring systems operate.

⭐ Key Unique Selling Points (USPs)
🧠 1. Personalized Behavioral Baseline

The system first learns a candidate’s natural gaze and head movement patterns

Detection is performed relative to the individual, not global rules

Significantly reduces bias and unfair flagging

Looking sideways for one person ≠ cheating for another

📊 2. Behavioral Anomaly Detection (Unsupervised ML)

Uses Isolation Forest to detect abnormal behavior

No labeled cheating dataset required

Operates on continuous gaze and head-pose features

This reflects real-world scenarios where cheating labels are unavailable.

⏱️ 3. Temporal Reasoning via Rolling Windows

Decisions are based on sustained behavior over time

Rolling feature windows capture patterns, not noise

Prevents instant or flickering alerts

⚖️ 4. False-Positive Reduction Engine

Risk scores are smoothed over time

Alerts are triggered only when confidence remains high

Prevents penalties due to brief distractions or natural movement

🔊 5. Multi-Modal Cheating Detection

The system combines:

Vision → gaze deviation & head pose

Audio → suspicious sound activity (whispering / multiple voices)

System behavior → window focus / tab switching

Cheating is flagged only when multiple independent signals agree.

🧾 6. Explainable Event Logging & Risk Timeline

Logs only meaningful events, not every frame

Generates a concise cheating risk timeline

Designed for human invigilator review

🏗️ System Architecture
Webcam Feed
   ↓
Face & Eye Landmark Detection
   ↓
Feature Extraction (gaze, yaw, pitch)
   ↓
Personalized Baseline Learning
   ↓
Rolling Window Aggregation
   ↓
Unsupervised Anomaly Detection
   ↓
Multi-Modal Signal Fusion
   ↓
Explainable Risk Output & Event Log

🧰 Technology Stack

Computer Vision	-OpenCV, MediaPipe
Machine Learning	-Scikit-learn (Isolation Forest)
Audio Analysis	-sounddevice, NumPy
System Monitoring	-pygetwindow
Backend Logic	-Python
Data Logging	-JSON

📂 Project Structure
ai_proctoring/
│
├── baseline/            # Personalized behavior modeling
├── anomaly/             # Isolation Forest detection
├── decision/            # Risk fusion & event logging
├── features/            # Vision, audio, system signals
├── main.py              # End-to-end pipeline
└── cheating_log.json    # Explainable risk timeline

🧪 How It Works (Execution Flow)

Baseline Phase

First 2 minutes used to learn natural behavior

Detection Phase

Behavioral features evaluated over time

Signal Fusion

Vision + Audio + System agreement

Risk Scoring

LOW / MEDIUM / HIGH

Event Logging

Human-readable cheating timeline generated
