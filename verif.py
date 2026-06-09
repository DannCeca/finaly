import cv2
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
import os

IMG_SIZE = (224, 224)

#
if not os.path.exists("modelo_upds.keras"):
    print("No existe modelo_upds.keras")
    exit()

model = load_model("modelo_upds.keras")

#
with open("class_names.txt", "r") as f:
    class_names = [line.strip() for line in f]

print("Clases:")
print(class_names)

#
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("No se pudo abrir la cámara")
    exit()

while True:

    ret, frame = cap.read()
    

    if not ret:
        break

    # 
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    # 
    img = cv2.resize(rgb, IMG_SIZE)

    # 
    img = np.expand_dims(img, axis=0)

    #
    img = preprocess_input(img)

    # 
    prediction = model.predict(img, verbose=0)[0]

    predicted_index = np.argmax(prediction)
    confidence = float(np.max(prediction))

    print("Probabilidades:")
    for i, p in enumerate(prediction):
        print(f"{class_names[i]} = {p:.4f}")

    if confidence > 0.60:

        label = class_names[predicted_index]

        cv2.putText(
            frame,
            f"{label} {confidence:.2f}",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 255, 0),
            2
        )

    else:

        cv2.putText(
            frame,
            "DESCONOCIDO",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 0, 255),
            2
        )

    cv2.imshow("Detector Logo UPDS", frame)

    tecla = cv2.waitKey(1)

    if tecla == 27:
        break

cap.release()
cv2.destroyAllWindows()