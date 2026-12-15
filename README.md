# Breast_Cancer_Detection
Clasificación de imágenes médicas de cáncer de mama (benigno vs. maligno) mediante fine-tuning de ResNet18 en PyTorch sobre el dataset BreastMNIST, con visualización de resultados y visor interactivo en Google Colab.
# Detección de Cáncer de Mama con CNN (ResNet18)

Proyecto de *Deep Learning* aplicado a imágenes médicas para la clasificación binaria de lesiones mamarias (**benigna** vs. **maligna**) utilizando transferencia de aprendizaje (*fine-tuning*) sobre la arquitectura **ResNet18** con **PyTorch** y el dataset **BreastMNIST** (`medmnist`).

> **Nota académica / informativa:** Este proyecto tiene fines educativos y de experimentación en visión por computador. No constituye una herramienta de diagnóstico médico ni sustituye la evaluación de profesionales de la salud.

---

## Características principales

* **Preprocesamiento adaptado a ResNet18:** redimensionado a `224x224`, conversión a 3 canales (`Grayscale(num_output_channels=3)`) y normalización (`mean=0.5`, `std=0.5`).
* **Transfer Learning / Fine-Tuning:** carga de `ResNet18` preentrenado y adaptación de la capa final (`model.fc`) a 2 clases (`benign` y `malignant`).
* **Entrenamiento con seguimiento del mejor modelo:** optimizador `Adam` (`lr=1e-4`), función de pérdida `CrossEntropyLoss` y guardado de los mejores pesos según la exactitud (*accuracy*) en validación.
* **Exploración e inferencia interactiva:** visualización en cuadrícula (`torchvision.utils.make_grid`) y widget interactivo (`ipywidgets`) para recorrer muestras de validación, comparar con la etiqueta real y revisar las probabilidades estimadas.

---

## Resultados experimentales (5 épocas)

En una ejecución de 5 épocas con `batch_size=32`:

* **Mejor *Validation Accuracy*:** `0.9103` (91.03 %, alcanzado en las épocas 4 y 5, con *Validation Loss* mínima de `0.2806`).
* **Comportamiento en entrenamiento:** *Training Accuracy* cercana al `99.82%–100%` hacia las últimas épocas, lo que sugiere un ajuste fuerte sobre el conjunto de entrenamiento y abre espacio para explorar regularización o *data augmentation* en futuras iteraciones.

---

## Tecnologías utilizadas

* **Python 3** & **Google Colab**
* **PyTorch** (`torch`, `torchvision`)
* **MedMNIST** (`BreastMNIST`)
* **NumPy**, **Matplotlib** e **IPyWidgets**

---

## Ejecución rápida

El proyecto está preparado para ejecutarse directamente en **Google Colab** (con soporte automático para `cuda` si hay GPU disponible o `cpu` en caso contrario):

1. Abre el notebook en Google Colab.
2. Ejecuta las celdas de instalación de dependencias (`medmnist` e `ipywidgets`) y carga de datos.
3. Entrena el modelo con `train_model(...)` y explora las predicciones con el visor interactivo.
