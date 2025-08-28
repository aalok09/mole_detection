import cv2
import os

class GenderModel:
    def __init__(self, prototxt, caffemodel):
        if not os.path.exists(prototxt):
            raise FileNotFoundError(f"Prototxt not found: {prototxt}")
        if not os.path.exists(caffemodel):
            raise FileNotFoundError(f"Caffemodel not found: {caffemodel}")

        self.model = cv2.dnn.readNetFromCaffe(prototxt, caffemodel)
        self.gender_list = ["Male", "Female"]

    def predict(self, image_path):
        image = cv2.imread(image_path)
        blob = cv2.dnn.blobFromImage(image, 1.0, (227, 227),
                                     (78.4263377603, 87.7689143744, 114.895847746),
                                     swapRB=False)
        self.model.setInput(blob)
        preds = self.model.forward()
        return self.gender_list[preds[0].argmax()]
