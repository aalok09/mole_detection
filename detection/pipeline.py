import os
from .gender_model import GenderModel
from .mole_model import MoleModel

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

class Pipeline:
    def __init__(self):
        prototxt = os.path.join(BASE_DIR, "saved_models", "gender_deploy.prototxt")
        caffemodel = os.path.join(BASE_DIR, "saved_models", "gender_net.caffemodel")

        self.gender_model = GenderModel(prototxt, caffemodel)
        self.mole_model = MoleModel()

    def run(self, image_path):
        mole_pred = self.mole_model.predict(image_path)
        gender_pred = self.gender_model.predict(image_path)
        return mole_pred, gender_pred
