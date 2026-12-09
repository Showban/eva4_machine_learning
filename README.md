# Clasificación de Imágenes CIFAR-10 — Optimización e Implementación Deep Learning

Proyecto correspondiente a la **Evaluación Sumativa 4** de la asignatura *Deep Learning (TIEL26)* — VisionTech Solutions.  
Incluye el diagnóstico de una CNN inicial, experimentación y mejora, optimización con TensorFlow Lite (LiteRT), pruebas automatizadas con `pytest` y GitHub Actions, y una aplicación web interactiva en Streamlit.

## Integrantes
- **[Nombre Integrante 1]**
- **[Nombre Integrante 2]**

## Estructura del repositorio
```text
.
├── .github/workflows/ci.yml      # Flujo de integración continua (GitHub Actions)
├── modelos/
│   ├── modelo_inicial.keras      # Modelo base original (sin modificar)
│   ├── modelo_mejorado.keras     # Mejor modelo obtenido en experimentación
│   └── modelo_optimizado.tflite  # Modelo cuantizado con TensorFlow Lite
├── tests/
│   └── test_modelo.py            # Pruebas automatizadas con pytest
├── app.py                        # Aplicación web en Streamlit
├── requirements.txt              # Dependencias del proyecto
└── README.md
