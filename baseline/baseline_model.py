import numpy as np
class BaselineModel:
    def __init__(self):
        self.gaze_values=[]

    def update(self,gaze,yaw, pitch):
        self.gaze_values.append([gaze,yaw, pitch])  

    def finalize(self):
        return {
            "mean": np.mean(self.gaze_values),
            "std": np.std(self.gaze_values)
        }      