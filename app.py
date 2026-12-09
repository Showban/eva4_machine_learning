import time
import numpy as np
import pandas as pd
import streamlit as st
import tensorflow as tf
from PIL import Image

CLASES = [
    "Avión", "Automóvil", "Pájaro", "Gato", "Ciervo",
    "Perro", "Rana", "Caballo", "Barco", "Camión"
]

RUTAS = {
    "Modelo Inicial (.keras)": "modelos/modelo_inicial.keras",
    "Modelo Mejorado (.keras)": "modelos/modelo_mejorado.keras",
    "Modelo Optimizado (.tflite)": "modelos/modelo_optimizado.tflite",
}


@st.cache_resource
def cargar_keras(ruta):
    return tf.keras.models.load_model(ruta, compile=False)


@st.cache_resource
def cargar_tflite(ruta):
    interpreter = tf.lite.Interpreter(model_path=ruta)
    interpreter.allocate_tensors()
    return interpreter


def predecir(nombre_modelo, datos):
    ruta = RUTAS[nombre_modelo]

    if ruta.endswith(".tflite"):
        interpreter = cargar_tflite(ruta)
        in_idx = interpreter.get_input_details()[0]["index"]
        out_idx = interpreter.get_output_details()[0]["index"]

        inicio = time.perf_counter()
        interpreter.set_tensor(in_idx, datos)
        interpreter.invoke()
        probs = interpreter.get_tensor(out_idx)[0]
        latencia_ms = (time.perf_counter() - inicio) * 1000
    else:
        modelo = cargar_keras(ruta)
        inicio = time.perf_counter()
        probs = modelo(datos, training=False).numpy()[0]
        latencia_ms = (time.perf_counter() - inicio) * 1000

    idx = int(np.argmax(probs))
    return {
        "Modelo": nombre_modelo,
        "Categoría": CLASES[idx],
        "Confianza (%)": round(float(probs[idx]) * 100, 2),
        "Latencia (ms)": round(latencia_ms, 2),
    }


# --- Interfaz ---
st.title("Sistema de Clasificación de Imágenes (CIFAR-10)")
st.write("Sube una imagen para clasificarla con el modelo inicial, mejorado u optimizado.")

archivo = st.file_uploader("Cargar imagen", type=["jpg", "jpeg", "png"])

if archivo is not None:
    imagen = Image.open(archivo).convert("RGB")
    st.image(imagen, caption="Imagen cargada", width=300)

    # Preprocesamiento a 32x32 normalizado [0, 1]
    datos = np.array(imagen.resize((32, 32)), dtype=np.float32) / 255.0
    datos = np.expand_dims(datos, axis=0)

    opcion = st.selectbox(
        "Selecciona el modelo a utilizar:",
        list(RUTAS.keys()) + ["Comparar los 3 modelos"]
    )

    if st.button("Clasificar imagen"):
        if opcion == "Comparar los 3 modelos":
            resultados = [predecir(m, datos) for m in RUTAS.keys()]
            st.subheader("Comparación de los 3 modelos")
            st.table(pd.DataFrame(resultados))
        else:
            res = predecir(opcion, datos)
            st.subheader("Resultado de la clasificación")
            st.write(f"**Modelo utilizado:** {res['Modelo']}")
            st.write(f"**Categoría predicha:** {res['Categoría']}")
            st.write(f"**Confianza estimada:** {res['Confianza (%)']}%")
            st.write(f"**Tiempo de inferencia:** {res['Latencia (ms)']} ms")

        st.caption("Nota: Un alto porcentaje de confianza no garantiza que la predicción sea correcta.")