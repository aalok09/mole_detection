from django.shortcuts import render
from django.core.files.storage import FileSystemStorage
import tensorflow as tf
import numpy as np
from PIL import Image
import os

# ---- Load Model ----
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(BASE_DIR, "detection", "mole_model.h5")


model = None
try:
    model = tf.keras.models.load_model(MODEL_PATH)
    print(" Model loaded successfully from:", MODEL_PATH)
except Exception as e:
    print(" Model load error:", e)


# ---- Home Page ----
def index(request):
    context = {}
    if request.method == "POST" and request.FILES.get("file"):
        uploaded_file = request.FILES["file"]
        fs = FileSystemStorage()
        filename = fs.save(uploaded_file.name, uploaded_file)
        file_url = fs.url(filename)

        prediction = " Model not loaded"
        confidence = None

        if model:
            try:
                img_path = os.path.join(fs.location, filename)
                img = Image.open(img_path).convert("RGB")
                img = img.resize((128, 128))

                #  Preprocessing
                img_array = np.array(img, dtype=np.float32) / 255.0
                img_array = np.expand_dims(img_array, axis=0)  # shape (1,128,128,3)

                result = model.predict(img_array)[0][0]  
                print("🔍 Prediction raw output:", result)

                if result > 1.0:
                    prediction = " Mole Detected"
                    confidence = result * 10
                else:
                    prediction = " No Mole Detected"
                    confidence = (1 - result) * 100

            except Exception as e:
                prediction = f" Error in prediction: {e}"

        context = {
            "file_url": file_url,
            "prediction": prediction,
            "confidence": f"{confidence:.2f}" if confidence is not None else None,
        }
        return render(request, "result.html", context)

    return render(request, "index.html")


# ---- Result Page (Direct Access) ----
def result(request):
    return render(request, "result.html")


# ---- About Page ----
def about(request):
    return render(request, "about.html")


# ---- Contact Page ----
def contact(request):
    if request.method == "POST":
        name = request.POST.get("name")
        email = request.POST.get("email")
        message = request.POST.get("message")

       
        context = {
            "success": True,
            "name": name,
        }
        return render(request, "contact.html", context)

    return render(request, "contact.html")
