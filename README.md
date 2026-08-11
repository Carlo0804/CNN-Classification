# 🍩 Clasificación de Personajes de Los Simpsons con Redes Neuronales Convolucionales (CNN)

Proyecto de **Deep Learning y Visión por Computador** orientado a la clasificación automática de imágenes de **18 personajes de la serie *Los Simpsons*** mediante Redes Neuronales Convolucionales (**CNN**).

El proyecto busca que una red neuronal aprenda automáticamente características visuales como **bordes, colores, formas y patrones**, aprovechando la estructura espacial de las imágenes para identificar correctamente a cada personaje.

---

## Descripción del Proyecto

Este proyecto implementa, compara y evalúa modelos basados en **Redes Neuronales Convolucionales (CNN)** para resolver un problema de clasificación multiclase de imágenes.

El objetivo principal es desarrollar un modelo capaz de recibir una imagen de un personaje de *Los Simpsons* y determinar automáticamente a cuál de las **18 clases disponibles** pertenece.

Para ello, se construyó un flujo completo de Deep Learning que contempla:

1. **Procesamiento y preparación de imágenes.**
2. **Normalización y división del dataset.**
3. **Construcción de una arquitectura CNN.**
4. **Entrenamiento y evaluación del modelo.**
5. **Detección y análisis del sobreajuste (Overfitting).**
6. **Aplicación de técnicas de regularización y Data Augmentation.**
7. **Evaluación de la capacidad de generalización del modelo.**

---

## Objetivos

* Desarrollar un modelo de **Deep Learning** capaz de clasificar imágenes de 18 personajes.
* Aplicar técnicas de procesamiento y normalización de imágenes.
* Implementar una arquitectura basada en **Redes Neuronales Convolucionales (CNN)**.
* Analizar el comportamiento del modelo durante el entrenamiento.
* Detectar problemas de **sobreajuste (Overfitting)**.
* Aplicar técnicas de regularización para mejorar la generalización.
* Evaluar el desempeño del modelo utilizando métricas de clasificación.
* Comparar el comportamiento del modelo antes y después de aplicar técnicas de optimización.

---

## Tecnologías Utilizadas

| Categoría                 | Tecnologías                                       |
| ------------------------- | ------------------------------------------------- |
| Lenguaje                  | Python                                            |
| Deep Learning             | TensorFlow, Keras                                 |
| Redes Convolucionales     | Conv2D, MaxPooling2D, Dropout, BatchNormalization |
| Procesamiento de imágenes | OpenCV                                            |
| Data Augmentation         | ImageDataGenerator                                |
| Manipulación de datos     | NumPy, Pandas                                     |
| Visualización             | Matplotlib                                        |
| Machine Learning          | Scikit-learn                                      |
| Entorno                   | Jupyter Notebook / Visual Studio Code             |

---

## Procesamiento de Datos

Antes del entrenamiento, las imágenes fueron sometidas a un proceso de preparación para asegurar que todas tuvieran un formato compatible con la red neuronal.

### Redimensionamiento

Todas las imágenes fueron estandarizadas a:

> **64 × 64 píxeles**

Para realizar este proceso se utilizó **OpenCV (cv2)**.

### Normalización

Los valores originales de los píxeles se encontraban en un rango de:

> **0 – 255**

Estos valores fueron normalizados a:

> **0.0 – 1.0**

La normalización permite trabajar con valores más pequeños y facilita la estabilidad y convergencia durante el entrenamiento de la red neuronal.

### División del Dataset

El dataset fue dividido de forma estratificada en tres conjuntos:

| Conjunto         |   Imágenes |
| ---------------- | ---------: |
| 🟢 Entrenamiento | **15.193** |
| 🔵 Validación    |  **3.799** |
| 🟠 Prueba        |    **890** |
| **Total**        | **19.882** |

La división estratificada permite mantener una distribución representativa de las diferentes clases en cada conjunto.

---

## Arquitectura de la CNN

La arquitectura inicial se construyó utilizando **3 bloques convolucionales progresivos**.

Cada bloque utiliza filtros de tamaño **3 × 3** y funciones de activación **ReLU**.

La arquitectura general puede representarse de la siguiente manera:

```text
Imagen de entrada
      │
      ▼
┌─────────────────┐
│ Conv2D - 32     │
│ ReLU            │
│ MaxPooling2D    │
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│ Conv2D - 64     │
│ ReLU            │
│ MaxPooling2D    │
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│ Conv2D - 128    │
│ ReLU            │
│ MaxPooling2D    │
└────────┬────────┘
         │
         ▼
      Flatten
         │
         ▼
   Dense - 128
         │
         ▼
      Softmax
         │
         ▼
      18 clases
```

La progresión de filtros permite que la red aprenda representaciones cada vez más complejas:

* **32 filtros:** detección de características visuales básicas.
* **64 filtros:** identificación de patrones intermedios.
* **128 filtros:** extracción de características visuales más complejas.

---

## Configuración Inicial

El modelo base fue entrenado utilizando la siguiente configuración:

| Parámetro             | Configuración                       |
| --------------------- | ----------------------------------- |
| Épocas                | **50**                              |
| Batch Size            | **64**                              |
| Optimizador           | **Adam**                            |
| Learning Rate         | **0.001**                           |
| Función de pérdida    | **Sparse Categorical Crossentropy** |
| Función de activación | **ReLU / Softmax**                  |
| Número de clases      | **18**                              |
| Tamaño de imagen      | **64 × 64**                         |

---

## Resultados del Modelo Base

Durante el entrenamiento del modelo inicial se observó una diferencia significativa entre el rendimiento sobre el conjunto de entrenamiento y el conjunto de validación.

El modelo alcanzó:

| Métrica                   |   Resultado |
| ------------------------- | ----------: |
| 🟢 Accuracy entrenamiento | **99,97 %** |
| 🔵 Accuracy validación    | **85,63 %** |

Aunque el accuracy de entrenamiento fue extremadamente alto, la diferencia respecto al conjunto de validación evidenció un problema de:

> **Overfitting (sobreajuste)**

Esto significa que el modelo logró aprender prácticamente a la perfección las imágenes utilizadas durante el entrenamiento, pero presentó una menor capacidad para generalizar frente a imágenes que no había visto anteriormente.

---

## Detección de Overfitting

La diferencia entre ambos resultados puede observarse de manera simplificada:

```text
Accuracy

100% ┤ ████████████████████  Entrenamiento: 99,97%
 90% ┤
 85% ┤ █████████████████     Validación:    85,63%
 80% ┤
     └────────────────────────────────────
```

La brecha entre entrenamiento y validación demuestra que el modelo base estaba memorizando características demasiado específicas de los datos de entrenamiento.

Por este motivo, se incorporaron técnicas de **regularización y aumento de datos**.

---

## Optimización y Regularización

Para reducir el sobreajuste y mejorar la capacidad de generalización del modelo se incorporaron diferentes técnicas.

### Dropout

**Dropout** permite desactivar aleatoriamente una proporción de neuronas durante el entrenamiento.

Esto ayuda a evitar que la red dependa excesivamente de determinadas neuronas y favorece el aprendizaje de representaciones más robustas.

### Batch Normalization

**Batch Normalization** permite normalizar las activaciones de las capas durante el entrenamiento.

Entre sus beneficios se encuentran:

* Mayor estabilidad durante el entrenamiento.
* Mejor comportamiento de los gradientes.
* Posibilidad de acelerar la convergencia.
* Reducción del riesgo de sobreajuste en determinados escenarios.

### Data Augmentation

Se utilizó **Data Augmentation** para generar variaciones artificiales de las imágenes de entrenamiento.

Esta técnica permite aumentar la diversidad de los datos mediante transformaciones como:

* Rotaciones.
* Desplazamientos.
* Zoom.
* Volteos.
* Variaciones de las imágenes originales.

El objetivo es evitar que el modelo memorice las imágenes de entrenamiento y mejorar su capacidad para reconocer personajes en imágenes nuevas.

---

## Resultados del Proyecto

El modelo inicial permitió identificar claramente un problema de **sobreajuste**, alcanzando un accuracy de entrenamiento de **99,97 %**, pero solamente **85,63 %** en validación.

A partir de este diagnóstico se implementaron técnicas de **Dropout, Batch Normalization y Data Augmentation**, buscando reducir la brecha entre entrenamiento y validación y mejorar la capacidad de generalización.

### Resumen

| Aspecto                        | Resultado                                           |
| ------------------------------ | --------------------------------------------------- |
| Número de personajes           | **18**                                              |
| Imágenes totales               | **19.882**                                          |
| Tamaño de entrada              | **64 × 64 píxeles**                                 |
| Accuracy entrenamiento inicial | **99,97 %**                                         |
| Accuracy validación inicial    | **85,63 %**                                         |
| Problema detectado             | **Overfitting**                                     |
| Técnicas aplicadas             | **Dropout, Batch Normalization, Data Augmentation** |

> Las métricas finales del modelo optimizado pueden incorporarse en esta sección para comparar directamente su rendimiento con el modelo base.

---

## Flujo de Trabajo

El proyecto sigue el siguiente flujo:

```text
Dataset de imágenes
        │
        ▼
Preprocesamiento
        │
        ├── Redimensionamiento 64×64
        └── Normalización 0–1
        │
        ▼
División del Dataset
        │
        ├── Entrenamiento
        ├── Validación
        └── Prueba
        │
        ▼
Construcción de CNN
        │
        ▼
Entrenamiento
        │
        ▼
Evaluación
        │
        ▼
Detección de Overfitting
        │
        ▼
Regularización
        │
        ├── Dropout
        ├── Batch Normalization
        └── Data Augmentation
        │
        ▼
Modelo optimizado
        │
        ▼
Clasificación de personajes
```

---
                
##  Aprendizajes y Habilidades Aplicadas

Durante el desarrollo de este proyecto se aplicaron y fortalecieron conocimientos en:

* Deep Learning.
* Redes Neuronales Convolucionales (CNN).
* Computer Vision.
* Procesamiento de imágenes.
* Clasificación multiclase.
* TensorFlow y Keras.
* OpenCV.
* Data Augmentation.
* Regularización mediante Dropout.
* Batch Normalization.
* Normalización de datos.
* Entrenamiento y validación de modelos.
* Detección y análisis de Overfitting.
* Evaluación de modelos de clasificación.
* Visualización de métricas de entrenamiento.

---

##  Autor

**Carlo Reyes Espinoza**

Estudiante de **Ingeniería en Informática**, con especialización en **Ciencia de Datos**.

---

## Licencia

Este proyecto fue desarrollado con fines **académicos y de aprendizaje**.
