import os
import numpy as np
import tensorflow as tf

RUTA_MODELO = os.path.join("modelos", "modelo_optimizado.tflite")


def cargar_interprete():
    interpreter = tf.lite.Interpreter(model_path=RUTA_MODELO)
    interpreter.allocate_tensors()
    return interpreter


def predecir(interpreter, imagen):
    in_idx = interpreter.get_input_details()[0]["index"]
    out_idx = interpreter.get_output_details()[0]["index"]
    interpreter.set_tensor(in_idx, imagen)
    interpreter.invoke()
    return interpreter.get_tensor(out_idx)


def test_existencia_y_carga_modelo():
    assert os.path.exists(RUTA_MODELO), "No se encontró el archivo del modelo."
    interpreter = cargar_interprete()
    assert interpreter is not None


def test_entrada_valida_32x32x3():
    interpreter = cargar_interprete()
    forma_esperada = tuple(interpreter.get_input_details()[0]["shape"])
    assert forma_esperada == (1, 32, 32, 3)

    entrada = np.random.rand(1, 32, 32, 3).astype(np.float32)
    salida = predecir(interpreter, entrada)
    assert salida is not None


def test_prediccion_diez_categorias_finitas():
    interpreter = cargar_interprete()
    entrada = np.random.rand(1, 32, 32, 3).astype(np.float32)
    salida = predecir(interpreter, entrada)

    assert salida.shape == (1, 10)
    assert np.all(np.isfinite(salida)), "La predicción contiene valores NaN o infinitos."


def test_clase_valida_entre_0_y_9():
    interpreter = cargar_interprete()
    entrada = np.random.rand(1, 32, 32, 3).astype(np.float32)
    salida = predecir(interpreter, entrada)
    clase = int(np.argmax(salida))

    assert 0 <= clase <= 9
    