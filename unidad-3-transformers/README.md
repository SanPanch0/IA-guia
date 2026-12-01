# Taller 04 – Arquitectura Transformer

Desarrollo de la **Guía de Práctica de Laboratorio 08** (Inteligencia Artificial SIS070, Unidad III): variantes de la arquitectura Transformer (BERT/BETO, GPT-2, ViT), casos de uso industriales y ajuste fino (fine-tuning) controlado de `distilbert-base-uncased` sobre el dataset `fancyzhx/ag_news`.

## Contenido de la carpeta

| Archivo | Descripción |
|---|---|
| `Taller04_Arquitectura_Transformer.ipynb` | **Entregable principal.** Cinco celdas de código (CELDA 1 a CELDA 5) con los análisis en Markdown, las conclusiones y las referencias. |
| `README.md` | Este archivo (material complementario). |
| `Resultados_Experimentos.csv` | *No incluido todavía.* Lo genera automáticamente la CELDA 5 al ejecutarse en Colab con los valores reales de los tres experimentos. Descárguelo desde el panel **Archivos** de Colab. |

## Requisitos

- Cuenta de Google con acceso a Google Colaboratory.
- Entorno de ejecución con **GPU NVIDIA T4**.
- Conexión a internet: los modelos (`dccuchile/bert-base-spanish-wwm-cased`, `gpt2`, `google/vit-base-patch16-224` y `distilbert-base-uncased`), el dataset y la imagen de COCO se descargan durante la ejecución.
- Librerías: la CELDA 1 instala `transformers datasets evaluate accelerate torch timm pillow requests`.

## Cómo ejecutar en Google Colab

1. Abra https://colab.research.google.com y vaya a **Archivo > Subir cuaderno**. Seleccione `Taller04_Arquitectura_Transformer.ipynb`.
2. Active la GPU en **Entorno de ejecución > Cambiar tipo de entorno de ejecución > GPU T4 > Guardar**. El cuaderno ya incluye esta preferencia en sus metadatos, pero conviene verificarla.
3. Ejecute las celdas **en orden**: CELDA 1 → CELDA 2 → CELDA 3 → CELDA 4 → CELDA 5. Lo más sencillo es usar **Entorno de ejecución > Ejecutar todas**.
   - La CELDA 1 se detiene con un mensaje si no detecta la GPU. No continúe en CPU.
   - Si Colab pide reiniciar la sesión después de la instalación, reiníciela y vuelva a ejecutar desde la CELDA 1.
4. Tiempo aproximado: unos minutos por experimento. El Experimento 2 es el más largo porque procesa 256 tokens durante 4 épocas.
5. Complete las secciones marcadas con 🔶 / ⏳ *pendiente* en las celdas Markdown con los valores que imprimen las celdas.
6. Descargue el cuaderno ejecutado (**Archivo > Descargar > Descargar .ipynb**) y `Resultados_Experimentos.csv` (panel **Archivos**).
7. Para publicarlo, use **Archivo > Guardar una copia en GitHub** con la ruta sugerida por la guía: `unidad-3-transformers/Taller04_Arquitectura_Transformer.ipynb`.

## Notas de diseño experimental

- Los hiperparámetros de la guía se mantienen sin cambios: `seed=42`, 1,200/300 muestras, lotes de 16/32, `fp16=True`. Cada experimento modifica solo lo que indica la guía: el Experimento 1 cambia `learning_rate` a 5e-3, y el Experimento 2 usa `max_length=256` y 4 épocas.
- Cada experimento vuelve a cargar los pesos originales de DistilBERT y escribe en su propio directorio (`./resultados_base`, `./resultados_exp1`, `./resultados_exp2`).
- Ajustes técnicos añadidos sin alterar el aprendizaje:
  - se liberan de la GPU los objetos de la celda anterior para no inflar la medición de VRAM;
  - se muestran las pérdidas por época y la distribución de clases predichas;
  - en la CELDA 5 se calcula cuántas noticias superan 128 y 256 tokens y se genera la tabla comparativa y el CSV.
- El código se probó de extremo a extremo con `transformers` 5.24 y `datasets` 5.2 usando un modelo sintético en miniatura (sin GPU). Esa prueba solo verificó que el código funciona; sus métricas no tienen valor y no figuran en ningún archivo.
