# Aportes de I3 al informe — Introducción, A4, A6 y Parte B

**Integrante:** Vásquez Rojas Davy Fabricio (I3 · Datos y exploración)
**Archivos de respaldo:** `src/data.py`, `notebooks/01_eda.ipynb`, `outputs/tables/tab01_*.csv`, `outputs/figures/fig01–fig04*.png`
**Nota de transparencia:** este borrador se apoyó en un agente de IA para estructurar y calcular; las respuestas conceptuales (A4, A6) deben reescribirse con palabras propias antes de la entrega, como exige la sección 7 de la guía. Todas las cifras citadas coinciden con `outputs/tables/` y con la ejecución del notebook.

---

## 1. Introducción (propuesta para el informe grupal)

Las plataformas de streaming no compiten solo por el catálogo: compiten por la atención de cada usuario en una pantalla donde hay más títulos disponibles de los que es posible explorar. En ese contexto, el sistema de recomendación es una parte central del producto y no un adorno del catálogo. Netflix lo ha descrito públicamente como una cadena de decisiones que va desde la generación de candidatos hasta el orden de las filas de la página de inicio, pasando por la clasificación del top-N y el re-ranking con señales de contexto y popularidad. El caso de estudio resume esa evolución en cuatro ideas: el enfoque híbrido en lugar de un único algoritmo, la frase «todo es una recomendación», la optimización de toda la página y el abandono de la predicción de calificaciones como objetivo principal.

Este trabajo toma esas lecciones y las aplica, a escala de prototipo, sobre **MovieLens 32M (`ml-32m`)** de GroupLens (Universidad de Minnesota), un conjunto abierto de 32 000 204 calificaciones de 200 948 usuarios sobre 87 585 películas entre enero de 1995 y octubre de 2023. No se busca replicar la arquitectura propietaria de Netflix, cuyos detalles no son públicos, sino comprobar con datos reales qué decisiones de diseño importan: cómo se prepara y se parte el historial sin filtrar el futuro, qué modelos compiten entre sí, cómo se evalúan con métricas de error y de ranking, y cómo se arma una página de inicio sin títulos repetidos para perfiles con distinta actividad.

El entregable se organiza en las partes del enunciado. La **Parte A** analiza el caso (enfoque híbrido, «todo es una recomendación», optimización de la página, rechazo del RMSE, *learning to rank*, contexto y ciclo fuera de línea–en línea). La **Parte B**, desarrollada en este documento y en `notebooks/01_eda.ipynb`, cubre la descripción y preparación de los datos, la dispersión, la cola larga, los patrones temporales, el filtrado justificado y la partición estrictamente temporal con cuantificación del arranque en frío. La **Parte C** implementa y ajusta cinco modelos (popularidad, Item-KNN, factorización de matrices, híbrido y re-ranking contextual); la **Parte D** los evalúa con RMSE, MAE, Precision@10, Recall@10 y NDCG@10 y diseña una prueba A/B; la **Parte E** arma tres páginas de inicio de cuatro filas; la **Parte F** sintetiza hallazgos, limitaciones y próximos pasos. El equipo de tres integrantes se repartió estos frentes y revisó de forma cruzada mediante ramas separadas en Git.

El dataset se descarga directamente desde un espejo público en Hugging Face, con URLs centralizadas en `data/cruda/ml-32m/hf-data-url.json`, y todas las particiones se generan con semilla fija (`RANDOM_SEED = 42`). El procesamiento usa tipos compactos y matrices dispersas de `scipy.sparse`, porque densificar la matriz usuario–película exigiría más de 18 GB de RAM. Los archivos pesados quedan fuera de Git y las tablas y figuras del informe se exportan a `outputs/`.

---

## 2. Parte A — A4. ¿Por qué Netflix y YouTube dejaron de centrarse en predecir calificaciones?

La predicción de calificaciones fue el problema que definió la primera etapa de los sistemas de recomendación, y el Premio Netflix (2006–2009) es su mejor ejemplo: durante tres años, cientos de equipos compitieron por reducir el RMSE unas centésimas sobre una matriz de estrellas. El resultado técnico fue valioso —popularizó la factorización de matrices y los modelos de conjunto—, pero también dejó una lección incómoda: mejorar el error de predicción no mejoraba necesariamente lo que el negocio medía. Netflix terminó eliminando las estrellas de su producto y hoy no podría predecir calificaciones aunque quisiera.

La razón principal es que **las valoraciones explícitas son ruidosas y están sesgadas por selección**. Un usuario califica aquello que decidió ver, y lo hace en un momento y un estado de ánimo concretos; la matriz resultante no es una muestra aleatoria de sus preferencias, sino el residuo de una decisión previa. A eso se suman diferencias culturales e individuales en el uso de la escala (hay quien nunca pone 5 y quien pone 5 a todo), el paso del tiempo (lo que gustaba en 2015 puede no gustar en 2023) y la escasez: en MovieLens 32M solo el **0,1886 %** de las celdas usuario–película está observado. Predecir con precisión una celda que casi nunca se observa dice poco sobre qué recomendar en una pantalla donde el usuario solo verá diez títulos.

Además, el RMSE mide la fidelidad a una etiqueta que no es el objetivo del producto. Si el sistema ordena mal el top-10, el usuario no lo percibe como un error de 0,8 estrellas: lo percibe como una mala recomendación y abandona la sesión. Por eso ambas empresas desplazaron la función objetivo hacia el **ranking** y hacia métricas de comportamiento: Netflix pasó de predecir estrellas a clasificar el top-N y luego a optimizar la página completa; YouTube optimiza minutos vistos y aprendizaje a partir de pruebas A/B, sin calificaciones explícitas. En ambos casos la métrica offline es un filtro inicial, no la decisión final: el procedimiento *offline–online* usa el RMSE o el NDCG para descartar ideas malas y luego valida con personas reales si la idea mejora el consumo.

Nuestros datos confirman el diagnóstico y obligan a matizarlo. La distribución de calificaciones está sesgada hacia arriba: **4,0 estrellas es el valor modal (26,3 %)** y las notas de 4,0 en adelante concentran el **50,0 %** del historial. Un predictor trivial que devuelva la media (3,55) obtiene un RMSE razonable sin haber aprendido nada sobre gustos, y un modelo que aprenda los sesgos de usuario y de película puede mejorarlo sin mejorar el ranking. Por eso el trabajo reporta **RMSE y MAE** para los modelos que predicen calificación (Item-KNN y factorización) y **Precision@10, Recall@10 y NDCG@10** para los cinco modelos, y discute explícitamente si el orden coincide. La conclusión que anticipamos es la del caso: el error de calificación y la calidad del ranking pueden ordenar distinto a los modelos, y la decisión de producto debe tomarse con la segunda familia de métricas.

---

## 3. Parte A — A6. Variables de contexto: qué usa Netflix y qué permite MovieLens

El caso describe tres variables de contexto que cambian la recomendación sin cambiar el catálogo. El **dispositivo** importa porque no es lo mismo recomendar en un televisor de pantalla grande —donde suele haber una decisión familiar y contenido más largo— que en una tableta que usa un niño, donde tienen sentido contenidos breves e infantiles. La **hora** importa porque a última hora de la noche el usuario puede aceptar contenido más maduro que a media tarde, cuando hay menores en casa. El **día de la semana** importa porque el fin de semana se busca «matar el tiempo» con películas, mientras que entre semana se prefieren series episódicas que encajan en un hueco. A estas variables el caso añade, de forma implícita, el perfil o la persona que usa la cuenta y la sesión de consumo.

MovieLens permite derivar dos de esas variables con precisión de segundos: `hora` (0–23) y `dia_semana` (0 = lunes), además de la fecha completa, a partir de `timestamp`. Con ellas construimos `franja_horaria` (`madrugada` 0–5, `manana` 6–11, `tarde` 12–17, `noche` 18–23). Los datos confirman que el contexto temporal describe **cuándo** se consume: la franja `noche` concentra el **33,6 %** de las interacciones, el domingo es el día más activo (**15,7 %**) y el fin de semana acumula el **29,9 %** en 2 de 7 días. Sin embargo, la calificación media es casi plana entre franjas (diferencia de **0,022 estrellas**), de modo que la hora no cambia *qué tan bien* se valora una película, sino *cuándo* y *cuánto* se consume. Esa evidencia justifica usar el contexto para **reordenar** recomendaciones (Parte C5) y no para predecir estrellas.

Lo que MovieLens **no** permite es igual de importante. No hay dispositivo, ni progreso de visualización, ni identidad de la persona dentro de la cuenta, ni sesión, ni ubicación, ni interacciones negativas (solo calificaciones de películas vistas). Por eso la fila «Seguir viendo» no es replicable, el efecto del dispositivo solo puede discutirse de forma conceptual y la afinidad contextual debe aproximarse con el género de las películas calificadas en cada franja. Hay además una limitación técnica que el informe debe declarar: los `timestamp` están en **UTC**, no en la hora local del usuario, de modo que las franjas son aproximadas y podrían desplazarse varias horas según el país. Aun así, el patrón agregado —valle en la madrugada, máximo nocturno, más actividad el fin de semana— es lo bastante marcado como para sostener un re-ranking contextual simple y auditable.

---

## 4. Parte B. Comprensión y preparación de los datos

### B.1 Fuente, trazabilidad y reproducción

Se usa **MovieLens 32M (`ml-32m`)** de GroupLens Research, distribuido con licencia académica y citado en APA (Harper y Konstan, 2015). Los cuatro archivos (`ratings.csv`, `movies.csv`, `tags.csv`, `links.csv`) se descargan desde el espejo público del equipo en Hugging Face, cuyas URLs están fijadas en `data/cruda/ml-32m/hf-data-url.json`; el notebook usa una caché local para no volver a descargar 877 MB en cada ejecución. El pipeline (`src/data.py`) lee `ratings.csv` por lotes con tipos compactos (`int32`, `float32`, `int64`), filtra, deriva las variables temporales, parte de forma temporal y escribe `data/procesado/` en Parquet con el esquema acordado por el equipo: `userId` (`int32`), `movieId` (`int32`), `rating` (`float32`), `timestamp` (`int64`), `fecha` (`datetime64[ns]`), `hora` (`int8`), `dia_semana` (`int8`) y `franja_horaria` (texto).

### B.2 Dimensiones, tipos, valores faltantes y duplicados

| Métrica | Valor |
| :--- | :--- |
| Calificaciones | 32 000 204 |
| Usuarios | 200 948 |
| Películas con al menos una calificación | 84 432 |
| Películas en el catálogo (`movies.csv`) | 87 585 |
| Valores nulos (todas las columnas de `ratings.csv`) | 0 |
| Pares `(usuario, película)` duplicados | 0 |
| Valores distintos de `rating` | 10 (0,5 a 5,0 en pasos de 0,5) |
| Rango temporal | 1995-01-09 11:46:44 a 2023-10-13 02:29:07 (UTC) |

El catálogo tiene 87 585 títulos, pero solo 84 432 aparecen en las calificaciones: 3 153 películas nunca fueron valoradas y no pueden entrar en la matriz. No hay nulos ni duplicados, así que no fue necesario imputar ni deduplicar; el problema de calidad no está en las celdas observadas sino en la **ausencia** de observaciones.

### B.3 Dispersión de la matriz usuario–película

| Conjunto | Filas | Usuarios | Películas | Celdas observadas | Celdas vacías |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Datos crudos | 32 000 204 | 200 948 | 84 432 | **0,1886 %** | 99,8114 % |
| Datos filtrados | 31 722 609 | 200 763 | 23 350 | **0,6767 %** | 99,3233 % |

En los datos crudos se observa **1 de cada 530 pares** usuario–película; tras el filtrado, 1 de cada 148. La densidad sube porque se eliminan películas, no interacciones. La consecuencia práctica es doble: cualquier representación densa es inviable (200 763 × 23 350 × 4 bytes = 18,8 GB solo para la matriz filtrada) y el sistema casi nunca observa el par exacto que intenta predecir, por lo que las métricas de ranking sobre el top-10 son más informativas que el error de calificación.

### B.4 Distribución de calificaciones y cola larga

![Figura 1](fig01_distribucion_ratings.png)

**Figura 1.** Distribución de las calificaciones (a) y porcentaje acumulado de interacciones con calificación mayor o igual a cada umbral (b). Fuente: MovieLens 32M, conjunto filtrado; elaboración propia.

La distribución está fuertemente sesgada hacia arriba: 4,0 es el valor más frecuente (**26,3 %**), seguido de 3,0 (**18,9 %**); las calificaciones de 4,0 en adelante concentran el **50,0 %** del historial, mientras que 0,5 estrellas apenas representa el **1,6 %**. Esa asimetría tiene dos consecuencias. Primero, explica por qué el RMSE puede ser engañoso: un predictor constante en la media (3,55) ya obtiene un error bajo sin modelar preferencias. Segundo, valida el umbral compartido `rating >= 4.0`: marca aproximadamente la mitad del historial como señal positiva, una proporción razonable para tratar la calificación como «vio y le gustó»; con 4,5 quedarían demasiado pocos positivos y con 3,5 se incluirían valoraciones tibias.

![Figura 2](fig02_cola_larga_popularidad.png)

**Figura 2.** Popularidad por puesto en escala log–log (a) y curva de concentración de Lorenz (b). Fuente: MovieLens 32M; elaboración propia.

La popularidad está extremadamente concentrada. El **10 % de las películas más vistas (2 335 títulos) concentra el 79,0 % de las calificaciones**, el 1 % más visto reúne el 28,2 % y el coeficiente de Gini es **0,855**. La mediana de calificaciones por película es de solo **112**, mientras que la media supera las **1 358**: la firma clásica de una cola larga. Para el proyecto esto implica tres cosas: la línea base por popularidad será difícil de superar en el top-10 porque el catálogo «seguro» es pequeño; las películas de la cola no pueden estimarse con vecinos ni factores; y el re-ranking con popularidad reproduce un sesgo real de la industria que el informe debe discutir como riesgo de diversidad.

### B.5 Actividad por usuario y por género

![Figura 3](fig03_actividad_usuarios_generos.png)

**Figura 3.** Distribución de la actividad por usuario en escalas logarítmicas (a) e interacciones por género (b). Fuente: MovieLens 32M; elaboración propia.

La actividad por usuario también tiene cola larga: la mediana es de **73 calificaciones**, el percentil 90 llega a **362**, el 99 a **1 276** y el máximo supera las **16 121**, con una media de 158. Esa asimetría justifica elegir tres perfiles reales (alto, moderado y bajo) en la Parte E: un usuario con pocas interacciones necesita filas de respaldo (Populares, Novedades) más que una personalización agresiva.

En los géneros domina **Drama (16,0 % de las interacciones por género, 13,86 millones, media 3,69)**, seguido por **Comedia (12,9 %, media 3,44)** y **Acción (11,1 %, media 3,48)**; Thriller (10,0 %) y Aventura (8,7 %) completan el grupo principal, mientras Horror queda en 2,8 % con una media más baja (3,32). Como un título pertenece a varios géneros, los porcentajes suman más de 100 % y deben leerse como peso relativo, no como participación del total. Esta distribución alimenta la fila «Su género favorito» y la afinidad contextual por franja horaria del re-ranking.

### B.6 Patrones por hora, día de la semana y franja horaria

![Figura 4](fig04_patrones_temporales.png)

**Figura 4.** Actividad por hora UTC (a), por día de la semana (b), mapa de calor día × hora (c), distribución por franja (d), evolución anual con cortes temporales (e) y calificación media por franja (f). Fuente: MovieLens 32M; elaboración propia.

La actividad no se reparte de forma uniforme: hay un valle profundo en la madrugada, un máximo a las **21:00 UTC (5,9 %)** y un volumen alto al final de la tarde y la noche (**33,6 % en la franja `noche`**, frente a 16,5 % en `manana`). El **domingo es el día más activo (15,7 %)** y el fin de semana acumula **29,9 %** en 2 de 7 días, por encima del 28,6 % que le correspondería por calendario. La calificación media, en cambio, es casi plana (diferencia de **0,022 estrellas** entre franjas): lo que cambia con la hora es cuánto se consume, no qué tan bien se valora. El volumen anual crece hasta 2018-2019 y luego se estabiliza; los cortes temporales caen en **2015-10** (validación) y **2018-09** (prueba).

Estos patrones justifican dos decisiones del equipo: usar `franja_horaria` como variable de contexto en el re-ranking y no usar una partición aleatoria, porque mezclaría 1995 con 2023 y permitiría «adivinar» el futuro con información del presente.

### B.7 Filtrado justificado

Se evaluaron varios umbrales de actividad mínima por película antes de fijar el valor definitivo:

| Mínimo de calificaciones | Películas conservadas | % del catálogo | Interacciones conservadas | % de interacciones |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 84 432 | 100,00 % | 32 000 204 | 100,00 % |
| 5 | 43 884 | 51,98 % | 31 921 467 | 99,75 % |
| 10 | 31 961 | 37,85 % | 31 842 705 | 99,51 % |
| **20** | **23 350** | **27,66 %** | **31 725 920** | **99,14 %** |
| 50 | 16 034 | 18,99 % | 31 498 689 | 98,43 % |
| 100 | 12 191 | 14,44 % | 31 228 923 | 97,59 % |

El umbral **20** es el punto donde se recorta la cola sin perder señal: conserva poco más de una cuarta parte de las películas y el 99,14 % de las interacciones. Un título con menos de 20 calificaciones en 28 años no permite estimar vecinos ni factores latentes y, tras la partición temporal, quedaría con un puñado de filas en `train`. El filtro de usuarios también se fija en 20, el mínimo que GroupLens ya aplica al construir el dataset, y se ejecuta **después** del filtro de películas para garantizar el umbral en la salida: se descartan 185 usuarios que caían por debajo y 61 082 películas. El conjunto final tiene **31 722 609 filas (99,13 %)**, **200 763 usuarios** y **23 350 películas**, con una media de 3,545.

### B.8 Partición temporal y arranque en frío

La partición es estrictamente cronológica: el 80 % más antiguo forma `train` y el 20 % más reciente, `test`; dentro de `train`, el 80 % más antiguo forma `train_sub` y el 20 % restante, `val`. El corte de prueba queda en **2018-09-01 19:38 UTC** y el de validación en **2015-10-22 15:32 UTC**. Las proporciones son exactas (80,0 % / 20,0 % y 80,0 % / 20,0 %) y no hay solapamiento temporal entre particiones.

| Partición | Filas | Usuarios | Películas | Rating medio | Densidad | Usuarios nuevos vs. su entrenamiento | Pares sin historial |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `train` | 25 378 087 | 169 848 | 20 952 | 3,534 | 0,713 % | — | 0 % |
| `train_sub` | 20 302 469 | 142 404 | 17 769 | 3,528 | 0,802 % | 0 | 0 % |
| `val` | 5 075 618 | 33 340 | 20 685 | 3,561 | 0,736 % | 27 444 | 89,24 % |
| `test` | 6 344 522 | 38 719 | 23 136 | 3,589 | 0,708 % | 30 915 | 88,03 % |

**Por qué no una partición aleatoria.** Un `train_test_split` repartiría interacciones de 2023 en el entrenamiento y de 2015 en la prueba, permitiendo que el modelo aprenda gustos, popularidad y factores latentes contaminados con el futuro. La división cronológica reproduce el uso real del sistema: se entrena con lo que ya ocurrió y se recomienda lo que viene después.

**El hallazgo de arranque en frío.** El corte global no solo separa fechas: separa **cohortes de usuarios**. En `test` hay **7 804 usuarios con historial en `train`** frente a 38 719 usuarios distintos; **30 915 usuarios (15,4 %) aparecen por primera vez después del corte**. Como cada usuario de MovieLens califica durante un periodo acotado (en promedio 174 calificaciones en `test` para los nuevos y 123 para los que ya existían), solo el **12,0 % de los pares de `test` tiene usuario y película conocidos**, y el **88,0 %** restante queda sin historial colaborativo. La causa dominante es el recambio de usuarios, no el estreno de películas: el **91,0 %** de los pares de `test` usa una película que sí estaba en `train`. En validación el patrón se repite (27 444 usuarios nuevos, 89,24 % de pares sin historial).

Este resultado tiene tres consecuencias que el informe debe declarar:

1. **Ranking:** solo **7 642 usuarios** cumplen la regla del equipo (presentes en `train` y con al menos un positivo en `test`). Es un tamaño manejable, pero mucho menor que los 38 719 usuarios de `test`; la tabla comparativa y el informe deben reportar `n_eval_users`.
2. **Predicción de calificación:** el 88 % de los pares de `test` son de arranque en frío, por lo que un modelo sin historial debe caer en un *fallback* (media global o popularidad). Conviene reportar RMSE y MAE tanto sobre todo `test` como sobre el subconjunto «en caliente» (12,0 %), porque el agregado estará dominado por el *fallback*.
3. **Producto:** los usuarios nuevos no se pueden personalizar con filtrado colaborativo; para ellos la página de inicio debe apoyarse en las filas Populares, Novedades y género global, y el re-ranking con popularidad es la política razonable.

Los pares con usuario o película desconocidos se excluyen de las matrices de similitud y los modelos usan un *fallback* explícito cuando no hay historial. `metadata_split.json` registra los conteos exactos de usuarios y películas nuevas, además de `usuarios_evaluables_ranking = 7 642`, para que la limitación quede trazable.

### B.9 Salidas y reproducibilidad

El notebook `01_eda.ipynb` se ejecuta de principio a fin con semilla 42 y produce: `fig01_distribucion_ratings.png`, `fig02_cola_larga_popularidad.png`, `fig03_actividad_usuarios_generos.png` y `fig04_patrones_temporales.png` a 300 dpi; las tablas `tab01_calidad_datos.csv`, `tab01_cola_larga.csv`, `tab01_generos.csv`, `tab01_patrones_temporales.csv`, `tab01_umbral_filtrado.csv` y `tab01_resumen_datos_split.csv`; y `data/procesado/` con `train.parquet`, `train_sub.parquet`, `val.parquet`, `test.parquet`, `movies_clean.parquet` y `metadata_split.json`. Se incluye además `data/procesado/dev_sample/` con 8 000 usuarios para pruebas rápidas de los modelos: por el recambio de cohortes, solo 290 usuarios de su `test` son evaluables, así que sirve para validar código y *fallbacks*, no para elegir hiperparámetros con potencia estadística. La evaluación final debe hacerse sobre las particiones completas.

---

## 5. Referencias (APA 7)

Amatriain, X. y Basilico, J. (2015). Recommender systems in industry: A Netflix case study. En F. Ricci, L. Rokach y B. Shapira (Eds.), *Recommender systems handbook* (2.ª ed., pp. 385–419). Springer. https://doi.org/10.1007/978-1-4899-7637-6_11

GroupLens Research. (2023). *MovieLens 32M dataset*. Universidad de Minnesota. https://grouplens.org/datasets/movielens/32m/

Harper, F. M. y Konstan, J. A. (2015). The MovieLens datasets: History and context. *ACM Transactions on Interactive Intelligent Systems, 5*(4), artículo 19. https://doi.org/10.1145/2827872

Ricci, F., Rokach, L. y Shapira, B. (Eds.). (2015). *Recommender systems handbook* (2.ª ed.). Springer.

---

## 6. Anexo de uso de IA — fila de I3

| Integrante | Herramienta / agente | Fecha | Parte o archivo | Qué se hizo con IA | Cómo se verificó o modificó |
| :--- | :--- | :--- | :--- | :--- | :--- |
| I3 | OpenCode (agente de código) | 2026-12-12 | `src/data.py`, `notebooks/01_eda.ipynb`, Parte B | Implementación del pipeline de descarga, filtrado, variables temporales y partición; cálculos de EDA; borrador de figuras y texto | Ejecución completa del notebook en kernel local y revisión de tipos con `assert`; contraste de cada cifra con `outputs/tables/`; reescritura manual de las respuestas A4 y A6 y del texto de la Parte B |

---

## 7. Notas para I1 e I2 (no se editó ningún archivo ajeno)

1. **`n_eval_users` ≈ 7 642.** Es el número de usuarios con historial en `train` y al menos un positivo en `test`; debe aparecer en `tab03_comparacion_modelos.csv` y en el informe. Los 38 719 usuarios de `test` incluyen 30 915 sin historial.
2. **RMSE en dos escenarios.** El 88 % de los pares de `test` son de arranque en frío; se sugiere reportar RMSE/MAE sobre todo `test` y sobre el subconjunto «en caliente» (12,0 %), indicando cuál se usa para ordenar los modelos.
3. **`fallback` obligatorio.** Item-KNN y factorización necesitan una predicción de respaldo (media global o popularidad) para usuarios/películas desconocidos; sin ella, el 88 % de `test` no se puede puntuar.
4. **`dev_sample` no es para decidir hiperparámetros.** Tiene 8 000 usuarios y solo 290 evaluables en su `test`; sirve para probar código y *fallbacks*. El tuning debe hacerse en `train_sub`/`val` completos.
5. **La popularidad es un rival fuerte.** El 10 % de las películas concentra el 79 % de las calificaciones; el top-10 global es casi el mismo para todos y será difícil de superar en NDCG.
6. **La afinidad contextual debe aprenderse solo en `train`.** `franja_horaria` está en UTC y la calificación media por franja es casi plana (0,022 estrellas): el contexto debe usarse para reordenar, no para predecir estrellas.
7. **Estructura de retorno de `load_processed()`:** incluye las cuatro particiones, `movies` y `metadata`; `summarize_splits()` acepta ese diccionario completo y ya calcula el arranque en frío contra `train_sub` para `val` y contra `train` para `test`.

---

## 8. Guion breve para los 3 minutos de exposición de I3

1. **Fuente y escala (30 s):** 32 millones de calificaciones, 200 948 usuarios, 28 años; descarga reproducible desde Hugging Face y procesamiento con tipos compactos y matrices dispersas.
2. **Lo que muestran los datos (90 s):** dispersión del 0,19 % (0,68 % tras filtrar), cola larga (el 10 % de películas concentra el 79 % de las calificaciones), 4,0 como valor modal (26,3 %) y patrones temporales claros (noche 33,6 %, domingo 15,7 %) con una calificación media casi plana entre franjas.
3. **Partición temporal y cold start (60 s):** corte en 2018-09, 80/20 exacto; 30 915 usuarios nuevos en `test`, 88 % de pares sin historial y solo 7 642 usuarios evaluables. Es la limitación central del prototipo y la razón por la que el informe separa RMSE de ranking.
4. **Decisiones de filtrado (30 s):** umbral 20 en películas y usuarios; 99,14 % de las interacciones conservadas y 27,66 % del catálogo; justificación con la tabla de sensibilidad.