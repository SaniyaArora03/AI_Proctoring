import cv2
import time
import mediapipe as mp
import numpy as np
from collections import deque

from baseline.baseline_model import BaselineModel
from anomaly.isolation_forest import train, predict
from decision.confidence_engine import compute_risk
from decision.event_logger import log_event
from features.audio_monitor import get_audio_activity
from features.system_monitor import is_exam_window_active


BASELINE_TIME = 120          
WINDOW_SIZE = 30             
RISK_HISTORY_SIZE = 10       

cap = cv2.VideoCapture(0)

mp_face = mp.solutions.face_mesh
face_mesh = mp_face.FaceMesh(refine_landmarks=True)

baseline = BaselineModel()
start_time = time.time()
baseline_done = False

feature_window = deque(maxlen=WINDOW_SIZE)
risk_history = deque(maxlen=RISK_HISTORY_SIZE)
last_logged_risk = "LOW"


while True:
    ret, frame = cap.read()
    if not ret:
        break

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = face_mesh.process(rgb)

    if result.multi_face_landmarks:
        face = result.multi_face_landmarks[0]

       
        left_eye = face.landmark[33]
        right_eye = face.landmark[263]
        nose = face.landmark[1]

    
        gaze_dev = right_eye.x - left_eye.x
        yaw = nose.x - ((left_eye.x + right_eye.x) / 2)
        pitch = nose.y - ((left_eye.y + right_eye.y) / 2)

        elapsed = time.time() - start_time

        
        if elapsed < BASELINE_TIME:
            baseline.update(gaze_dev, yaw, pitch)

            cv2.putText(
                frame,
                "Learning Baseline...",
                (30, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0, 255, 255),
                2
            )

       
        else:
            if not baseline_done:
                train(np.array(baseline.data))
                baseline_done = True

            
            features = [gaze_dev, yaw, pitch]
            feature_window.append(features)

            if len(feature_window) == WINDOW_SIZE:
                window_mean = np.mean(feature_window, axis=0)
                anomaly_score = predict(window_mean)
            else:
                anomaly_score = 0

            
            risk, confidence = compute_risk(anomaly_score, duration=5)
            risk_history.append(confidence)
            smoothed_conf = np.mean(risk_history)

            
            audio_flag, audio_level = get_audio_activity()
            window_active = is_exam_window_active("AI Proctoring")

            signal_count = 0

            if smoothed_conf > 0.5:      
                signal_count += 1
            if audio_flag:               
                signal_count += 1
            if not window_active:        
                signal_count += 1

            
            if signal_count >= 2:
                final_risk = "HIGH"
            elif signal_count == 1:
                final_risk = "MEDIUM"
            else:
                final_risk = "LOW"

            
            if final_risk != last_logged_risk and smoothed_conf > 0.4:
                log_event(
                    risk=final_risk,
                    confidence=smoothed_conf,
                    reason="Multi-modal agreement (vision + audio/system)"
                )
                last_logged_risk = final_risk

           
            display_text = f"Risk: {final_risk} | Confidence: {smoothed_conf:.2f} | Signals: {signal_count}"

            cv2.putText(
                frame,
                display_text,
                (30, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.9,
                (0, 0, 255),
                2
            )

    cv2.imshow("AI Proctoring", frame)

    if cv2.waitKey(1) & 0xFF == 27:
        break


cap.release()
cv2.destroyAllWindows()
