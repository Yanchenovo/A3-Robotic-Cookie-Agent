import numpy as np
def rotated(scene):
    return scene is not None and abs(float(scene.source_box.rotation[:,0] @ scene.target_box.rotation[:,0]))<.8

def near_view(age,stable,dp,dr):
    return age>=85 and stable>=8 and 0<=dp<=.006 and 0<=dr<=.045
