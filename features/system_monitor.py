import time
import pygetwindow as gw

def is_exam_window_active(window_title="AI Proctoring"):
    active = gw.getActiveWindow()
    if active:
        return window_title in active.title
    return False
