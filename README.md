# Clasificador de dígitos MNIST — Aplicación web interactiva

Aplicación web construida con **FastAPI** y **TensorFlow/Keras** que convierte un modelo de Red Neuronal Convolucional (CNN) entrenado sobre MNIST en una plataforma interactiva con tres vistas orientadas a distintos casos de uso: inferencia directa en tiempo real, aprendizaje guiado de escritura y práctica de operaciones matemáticas con reconocimiento de múltiples dígitos.

---

## Vistas de la aplicación

### 1. Clasificador (`/`)
Vista principal enfocada en la **aplicación directa del modelo predictivo**:
- **Lienzo interactivo (`280×280`)**: soporte para mouse y pantallas táctiles (`pointer` events), control de grosor de trazo (`8–32 px`), botón **Deshacer** (historial de hasta 20 trazos) y **Limpiar**.
- **Auto-predicción en tiempo real**: al levantar el puntero, envía automáticamente el trazo a `/api/predict` (con *debounce* de `120 ms`).
- **Carga de imágenes**: permite subir archivos (`PNG`, `JPG`, etc.) hacia `/api/predict-file`, soportando fondos claros u oscuros y transparencias.
- **Inspección del resultado**: muestra el dígito predicho, el porcentaje de confianza, la latencia en milisegundos, la **entrada procesada `28×28`** tal como la recibe la CNN y la distribución de probabilidades para los 10 dígitos (`0–9`).
- **Panel de métricas**: consulta `/api/metrics` para mostrar exactitud en *test* (10,000 imágenes), exactitud en validación, pérdida y número de parámetros del modelo.

### 2. Educación (`/education`)
Vista pensada como **caso práctico guiado** para aprender a trazar los números del `0` al `9`:
- **Selector de dígitos (`0–9`)** y **guía visual opcional** superpuesta sobre el lienzo.
- **Validación pedagógica**: evalúa el trazo contra `/api/predict` exigiendo coincidencia con el dígito objetivo y una confianza mínima de `0.70` (`PASS_CONFIDENCE`).
- **Retroalimentación inmediata**: distingue entre lienzo vacío, acierto, trazo poco firme o confusión con otro dígito.
- **Progreso persistente**: guarda los dígitos completados en `localStorage` (`mnist_edu_completed`) y muestra el conteo de estrellas (`★ X / 10`).

### 3. Matemáticas (`/maths`)
Vista de **corrección automática de ejercicios matemáticos escolares** con soporte para **números de uno o más dígitos**:
- **Configuración dinámica**:
  - Operaciones: **Mixto**, **Suma (`+`)**, **Resta (`−`)** y **Multiplicación (`×`)**.
  - Niveles de dificultad: **Fácil**, **Medio** y **Difícil**.
- **Lienzo amplio (`420×220`)**: permite escribir resultados de múltiples cifras (por ejemplo, `7`, `14`, `42`) dejando un pequeño espacio entre dígitos.
- **Segmentación y lectura automática**: envía el lienzo a `/api/predict-number`, que separa los dígitos de izquierda a derecha y los evalúa en un único lote de inferencia.
- **Desglose visual**: además de indicar si la respuesta es correcta, muestra las miniaturas `28×28` de cada dígito detectado junto con su confianza individual.
- **Marcador y racha**: contabiliza respuestas correctas, racha actual y total de ejercicios resueltos en `localStorage` (`mnist_maths_stats`).

---

## Arquitectura aplicativa

```text
Navegador (HTML5 Canvas / Fetch API)
   │
   ├── /            ──► static/index.html + app.js
   ├── /education   ──► static/education.html + education.js
   └── /maths       ──► static/maths.html + maths.js
           │
           ▼
   FastAPI (app.py)
     ├── decode_base64_image / PIL Image
     └── DigitClassifier (src/inference.py)
           ├── src/preprocess.py  (inversión automática, recorte, escala 20×20 y centrado por masa en 28×28)
           └── artifacts/mnist_cnn.keras  (CNN cargada una vez al iniciar con warm-up)
```

### Flujo de preprocesamiento (`src/preprocess.py`)
Para que los trazos dibujados por usuarios o subidos desde archivo se comporten como ejemplos reales de MNIST:
1. **Normalización de fondo (`_prepare_gray_array`)**: convierte a escala de grises, detecta automáticamente si el fondo es claro (inspeccionando los bordes) para invertirlo a fondo oscuro con trazo blanco, y elimina ruido tenue (`< 20.0`).
2. **Segmentación multi-dígito (`segment_digits_pil_image`)**: en `/maths`, proyecta la tinta sobre el eje horizontal para separar dígitos contiguos de izquierda a derecha e ignora puntos residuales diminutos cuando existen otros trazos.
3. **Protocolo de centrado MNIST (`_crop_and_center_digit`)**: recorta al *bounding box* del dígito, escala proporcionalmente para que el lado mayor mida `20 px`, lo coloca en un marco `28×28` y lo desplaza para alinear su **centro de masa** con `(14, 14)`.

### Servicio de inferencia (`src/inference.py`)
- `DigitClassifier.load()` carga `artifacts/mnist_cnn.keras` una sola vez durante el evento `lifespan` de FastAPI y ejecuta un *warm-up* para evitar latencia de compilación de grafo en la primera petición.
- `predict(image)` procesa un único dígito y devuelve predicción, probabilidades (`0–9`), vista previa `28×28` en base64 y latencia.
- `predict_number(image)` segmenta múltiples dígitos, ejecuta `model.predict` en un solo *batch* y reconstruye el número entero junto con el detalle por dígito.

---

## Referencia de la API REST

La documentación interactiva (Swagger UI) está disponible en `http://localhost:8000/docs`.

| Método | Ruta | Descripción |
| --- | --- | --- |
| `GET` | `/` | Interfaz del clasificador principal |
| `GET` | `/education` | Interfaz de práctica guiada de números |
| `GET` | `/maths` | Interfaz de ejercicios matemáticos multi-dígito |
| `GET` | `/health` | Estado del servicio y confirmación de carga del modelo |
| `GET` | `/api/metrics` | Métricas de evaluación del modelo entrenado |
| `POST` | `/api/predict` | Predicción de un dígito desde imagen base64 (`data URL`) |
| `POST` | `/api/predict-file` | Predicción de un dígito desde archivo (`multipart/form-data`) |
| `POST` | `/api/predict-number` | Segmentación y predicción de números de 1 o más dígitos desde base64 |

### Ejemplos de respuesta

**`GET /health`**
```json
{
  "status": "ok",
  "model_loaded": true
}
```

**`POST /api/predict`** (entrada: `{"image": "data:image/png;base64,..."}`)
```json
{
  "digit": 7,
  "confidence": 0.9984,
  "probabilities": [0.0, 0.0002, 0.0005, 0.0003, 0.0, 0.0, 0.0, 0.9984, 0.0001, 0.0005],
  "is_blank": false,
  "processed_preview": "data:image/png;base64,...",
  "latency_ms": 24.15
}
```

**`POST /api/predict-number`** (entrada: `{"image": "data:image/png;base64,..."}`)
```json
{
  "number": 14,
  "digits": [
    {
      "digit": 1,
      "confidence": 0.9961,
      "processed_preview": "data:image/png;base64,..."
    },
    {
      "digit": 4,
      "confidence": 0.9918,
      "processed_preview": "data:image/png;base64,..."
    }
  ],
  "confidence": 0.9918,
  "is_blank": false,
  "latency_ms": 28.4
}
```

---

## Estructura del proyecto

```text
keras-mnist/
├── app.py                  # Servidor FastAPI, rutas web y endpoints de la API
├── src/
│   ├── __init__.py
│   ├── train.py            # Entrenamiento de la CNN, evaluación y guardado de artefactos
│   ├── preprocess.py       # Normalización, segmentación multi-dígito y centrado MNIST (28×28)
│   └── inference.py        # Carga del modelo, warm-up e inferencia (1 dígito y multi-dígito)
├── static/
│   ├── index.html          # Vista principal: Clasificador (/)
│   ├── styles.css          # Estilos del clasificador
│   ├── app.js              # Lógica del lienzo, carga de archivos y métricas
│   ├── education.html      # Vista educativa (/education)
│   ├── education.css       # Estilos de la vista educativa
│   ├── education.js        # Práctica guiada 0–9 y progreso en localStorage
│   ├── maths.html          # Vista de matemáticas (/maths)
│   ├── maths.css           # Estilos de la vista de matemáticas
│   └── maths.js            # Generador de operaciones, validación multi-dígito y racha
├── artifacts/
│   ├── mnist_cnn.keras     # Modelo CNN entrenado
│   └── metrics.json        # Métricas de evaluación en test
├── tests/
│   └── test_app.py         # Pruebas unitarias y de integración (preprocesamiento y API)
├── Dockerfile              # Imagen lista para despliegue
├── requirements.txt        # Dependencias de producción
└── model.py                # Script original conservado como referencia
```

---

## Instalación y uso local

### 1. Crear entorno e instalar dependencias

```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# Linux / macOS:
# source .venv/bin/activate

pip install -r requirements.txt
```

### 2. Entrenar el modelo (opcional si ya existe `artifacts/mnist_cnn.keras`)

```bash
python -m src.train
```

### 3. Iniciar la aplicación web

```bash
uvicorn app:app --host 0.0.0.0 --port 8000
```

Una vez iniciado el servidor, accede desde tu navegador a:
- Clasificador principal: `http://localhost:8000`
- Educación: `http://localhost:8000/education`
- Matemáticas: `http://localhost:8000/maths`
- Documentación interactiva (Swagger): `http://localhost:8000/docs`

---

## Pruebas automatizadas

La suite en [tests/test_app.py](file:///C:/Users/Personal/Documents/keras-mnist/tests/test_app.py) valida el preprocesamiento (lienzo vacío, inversión automática de fondo claro, decodificación base64 y segmentación multi-dígito) y los endpoints HTTP (`/health`, `/`, `/education`, `/maths`, `/api/metrics`, `/api/predict`, `/api/predict-file` y `/api/predict-number`).

```bash
python -m pytest -v
```

---

## Despliegue con Docker

```bash
docker build -t keras-mnist-web .
docker run -p 8000:8000 keras-mnist-web
```
