from PIL import Image
import os

carpetas = [
    "dataset/UPDS",
    "dataset/NO_UPDS"
]

for carpeta in carpetas:

    for archivo in os.listdir(carpeta):

        ruta = os.path.join(carpeta, archivo)

        try:
            img = Image.open(ruta)

            img = img.convert("RGB")

            img.save(ruta)

            print("Convertida:", ruta)

        except Exception as e:
            print("Error:", ruta)
            print(e)

print("Proceso terminado")