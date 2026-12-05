# Proyecto 3: Ojo en órbita

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/anton-p0g/Proyecto-AAPI/blob/main/Ojo_en_orbita.ipynb)

**Grupo C**

- Anton Pogromskyy Mozharskyi (anton.pogromskyy@alumnos.upm.es)
- Diego Mateo Fernández (diego.mateofer@alumnos.upm.es)

Proyecto con EuroSAT RGB y multiespectral para la asignatura Algoritmos y Arquitecturas para Procesado de Imágenes.
Estudiamos si un algoritmo puede descubrir usos del suelo a partir de imágenes de satélite.

Link a la demo: https://drive.google.com/file/d/1TTpuerM1z3utMk-8GPbTy3o_CAJn9DLp/view

## El reto

¿Puede un algoritmo descubrir los usos del suelo a partir de imágenes de satélite? Para responder, comparamos distintas formas de representar cada imagen y estudiamos qué grupos aparecen cuando aplicamos k-means sin usar las etiquetas. Después usamos kNN como referencia supervisada para comprobar hasta qué punto esas mismas representaciones permiten reconocer las clases cuando disponemos de ejemplos etiquetados.

## Dataset y preparación

Trabajamos con **EuroSAT**, un conjunto de 27.000 imágenes de Sentinel-2 que recoge diez clases de uso y cobertura del suelo. Para el proyecto seleccionamos **8.000 parches RGB de 64 × 64 píxeles, 800 por clase**.

Empezamos con las imágenes multiespectrales porque su georreferenciación nos permite localizar cada parche. Dentro de cada clase, filtramos imágenes con huellas visuales muy parecidas mediante dHash y seleccionamos los parches por cuotas en una cuadrícula de 200 km para conservar, en lo posible, su distribución geográfica. Después recuperamos los JPG de los mismos parches para los apartados A, B y C. En el apartado D volvemos a los TIFF de esos mismos parches para usar el infrarrojo.

- [Descargar el subconjunto RGB desde OneDrive](https://upm365-my.sharepoint.com/:u:/g/personal/anton_pogromskyy_alumnos_upm_es/IQCVHas6nvyzQ5q_0426Mu43AUznmqcDQGyoeKBE_wm5yg8?e=rYR1dK&download=1) (`EuroSAT_RGB_800.zip`, **26,6 MiB**).
- [Descargar el subconjunto multiespectral desde OneDrive](https://upm365-my.sharepoint.com/:u:/g/personal/anton_pogromskyy_alumnos_upm_es/IQDDlnS2fWySRLm8upRA66EDASPPG5FjaqVpGkZMUQGmlRM?download=1) (`EuroSAT_MS_800.zip`, **586 MiB**, 13 bandas en GeoTIFF).
- [Descargar las características precalculadas desde OneDrive](https://upm365-my.sharepoint.com/:u:/g/personal/anton_pogromskyy_alumnos_upm_es/IQCNndBnJCd1RaWCgisxMQwTAfoenZTg5pFc5_1RbkJLixM?e=THLtSs&download=1) (**82,4 MiB**).

El conjunto original se distribuye con licencia MIT. [Repositorio oficial de EuroSAT](https://github.com/phelber/EuroSAT) | [Artículo de Helber y colaboradores](https://doi.org/10.1109/JSTARS.2019.2918242)

## Cómo lo hicimos

### A. Extracción de características

Para describir el color calculamos la media, la desviación típica, la asimetría y la curtosis de los canales en RGB, HSV y Lab. Para representar la textura usamos **Haralick**, que resume cómo se relacionan las intensidades de píxeles próximos, y **LBP**, que cuenta patrones locales. Evaluamos estos tres descriptores por separado y también combinamos color y textura en un único vector. Además, extraemos los embeddings de imagen de **ResNet50** y **CLIP ViT-B/32** con sus pesos preentrenados.

### B. Anotación semántica con CLIP

Usamos CLIP en modo _zero-shot_. Comparamos el vector de cada imagen con los vectores de diez frases en inglés y asignamos la clase de la frase más parecida. Partimos de la plantilla `a satellite photo of ...` y probamos tanto nombres de clases como descripciones de lo que se ve desde arriba. Después revisamos las matrices de confusión y comentamos cinco fallos para entender qué descripciones ayudaban y qué clases seguían confundiéndose.

| Versión de los prompts        |   Exactitud |
| ----------------------------- | ----------: |
| V1 con el nombre de la clase  |     41,69 % |
| V2 con descripciones visuales |     45,62 % |
| V2 revisada                   | **52,60 %** |

### C. Agrupamiento y búsqueda con FAISS

Aplicamos **k-means** con diez grupos a cada representación. Usamos la **silueta** para medir la separación relativa de los grupos y el **ARI** para comprobar cuánto coinciden con las clases oficiales, ajustando por azar. Con los embeddings de ResNet50 dibujamos un mapa t-SNE y lo coloreamos por clase y por grupo para localizar las mezclas.

Para la referencia supervisada, separamos **6.400 parches de referencia y 1.600 de consulta**, manteniendo la proporción de cada clase. Predecimos por votación entre los cinco vecinos más cercanos y comparamos dos índices de FAISS. `IndexFlatL2` busca de forma exhaustiva e `IndexIVFFlat` reparte los vectores en 64 celdas y consulta las cuatro más próximas.

| Descriptor        |   Silueta |       ARI | Exactitud kNN exhaustivo | Exactitud kNN con IVF |
| ----------------- | --------: | --------: | -----------------------: | --------------------: |
| Momentos de color |     0,170 |     0,204 |                  74,19 % |               73,56 % |
| Haralick          | **0,328** |     0,276 |                  68,19 % |               68,19 % |
| LBP               |     0,194 |     0,327 |                  69,31 % |               68,56 % |
| Color + textura   |     0,167 |     0,340 |                  85,13 % |               84,75 % |
| ResNet50          |     0,104 | **0,536** |              **90,69 %** |           **90,63 %** |
| CLIP              |     0,115 |     0,450 |                  88,13 % |               87,13 % |

En nuestra ejecución en **Google Colab**, IVF redujo el tiempo medio por consulta de **10,675 a 0,860 ms** con ResNet50 y de **1,520 a 0,181 ms** con CLIP. Esto supone aceleraciones de **12,41×** y **8,39×**, respectivamente. Los tiempos se midieron con consultas individuales y pueden variar según el entorno.

### D. Infrarrojo

Usamos los TIFF de Sentinel-2 de los mismos 8.000 parches. Mostramos los parches en **falso color** (B08, B04, B03), en el que la vegetación aparece roja y el agua oscura. Calculamos tres índices espectrales por píxel: **NDVI** para la vegetación, **NDWI** para el agua y **NDBI** para las superficies construidas. Les aplicamos los mismos cuatro momentos del apartado A, junto con las bandas B08 y B11, y obtenemos 20 características por parche. También extraemos embeddings de ResNet50 sobre la composición en falso color. Mantenemos el k-means, el kNN y la partición del apartado C.

| Descriptor                   | Silueta |   ARI | Exactitud kNN exhaustivo |
| ---------------------------- | ------: | ----: | -----------------------: |
| Infrarrojo                   |   0,248 | 0,285 |                  84,00 % |
| Color + textura + infrarrojo |   0,171 | 0,390 |                  89,75 % |
| ResNet50 falso color         |   0,127 | 0,534 |                  90,31 % |

## Qué descubrimos

ResNet50 obtiene los grupos más parecidos a las clases oficiales y la mayor exactitud con kNN, aunque las clases solo se recuperan parcialmente mediante agrupamiento. Por ejemplo, un grupo de ResNet50 reúne **561 parches de River y 472 de Highway**. Al revisar las imágenes, vimos que ambos tipos de parche suelen mostrar una franja alargada que atraviesa el paisaje. También encontramos un grupo que mezcla **487 parches de Forest y 224 de SeaLake**, con ejemplos en los que predominan superficies visualmente uniformes. Estas mezclas muestran que un rasgo visual compartido puede unir parches que EuroSAT clasifica por separado.

El infrarrojo deshace una de las dos mezclas. Si medimos qué parte de los parches de cada pareja cae en un grupo donde su clase es mayoría, **Forest y SeaLake** pasan del 81,8 % con ResNet50 en RGB al **99,3 %** con ResNet50 en falso color. **River y Highway**, en cambio, apenas mejoran con la red (del 61,1 % al 65,9 %), porque sigue agrupando por la forma alargada. Los índices espectrales separan mejor esta pareja (83,5 %). Al añadir el infrarrojo a los descriptores clásicos, la exactitud con kNN sube del 85,13 % al **89,75 %**.

## Cómo reproducir los resultados

### En Google Colab

1. Abrimos el cuaderno principal con el botón **Open in Colab** y ejecutamos la celda inicial, que instala las dependencias de [`requirements.txt`](requirements.txt).
2. El cuaderno descarga y descomprime los parches RGB y multiespectrales en `data/` y recupera las características precalculadas en `results/`. Si alguna característica sigue faltando, el apartado correspondiente (A o D) la calcula y la guarda. El cuaderno del repositorio conserva las tablas y figuras de la ejecución de referencia.

### En local

Desde la raíz del repositorio instalamos el entorno con `uv` y Python 3.13.

```bash
uv sync --locked
```

## Cuadernos del repositorio

| Cuaderno                                                       | Contenido                                                                    |
| -------------------------------------------------------------- | ---------------------------------------------------------------------------- |
| [`Ojo_en_orbita.ipynb`](Ojo_en_orbita.ipynb)                   | Análisis principal con los apartados A, B, C y D y sus resultados.           |
| [`01_preparacion_eurosat.ipynb`](01_preparacion_eurosat.ipynb) | Filtrado visual, muestreo geográfico y exportación del subconjunto RGB.      |
| [`EDA_EUROSAT.ipynb`](EDA_EUROSAT.ipynb)                       | Exploración del conjunto RGB y de sus espacios de color.                     |
| [`EDA_Multiespectral.ipynb`](EDA_Multiespectral.ipynb)         | Exploración de las bandas de Sentinel-2, incluido el infrarrojo cercano B08. |
