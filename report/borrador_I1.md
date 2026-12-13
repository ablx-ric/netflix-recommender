# Aportes de I1 al informe: A1, A5, A8 y Parte C

**Integrante:** Cruz Zuta Enoc Nehemías (I1 · Modelado y tuning)
**Archivos de respaldo:** `src/models.py`, `notebooks/02_experimentos.ipynb`, `outputs/tables/tab02_tuning_hiperparametros.csv`, `outputs/tables/tab02_resumen_mejores.csv`, `outputs/tables/best_params.json`, `outputs/figures/fig05_tuning_modelos.png`
**Nota de transparencia:** este borrador se preparó con apoyo de un agente de IA (Claude Code), que implementó y ejecutó los experimentos. Las respuestas conceptuales (A1, A5, A8) deben reescribirse con palabras propias antes de la entrega, como exige la sección 7 de la guía. Todas las cifras son de **validación** (`train_sub` → `val`, 5 781 usuarios evaluables) y coinciden con `outputs/tables/`. Las cifras finales sobre `test` las reporta I2 en la Parte D.

---

## 1. Parte A. A1: ¿Por qué Netflix adopta un enfoque híbrido en lugar de un único algoritmo?

Netflix no confía su página de inicio a un solo modelo, por potente que sea, porque cada familia de algoritmos ve una parte distinta del problema. Los métodos de vecindario capturan relaciones locales («quien vio esto también vio aquello»). Los modelos de factores latentes resumen gustos globales en pocas dimensiones. Los modelos de popularidad y tendencia saben qué está ocurriendo ahora, y los modelos basados en contenido o metadatos resuelven el arranque en frío de títulos nuevos. El caso muestra que la mejora del Premio Netflix no provino de un algoritmo ganador, sino de **combinar** cientos de predictores cuyos errores eran parcialmente independientes. Un único modelo de aprendizaje profundo podría, en teoría, aprender todas esas señales, pero en la práctica exige muchos más datos y cómputo, es difícil de interpretar y depurar, y concentra el riesgo: si falla ante un cambio de catálogo o de comportamiento, falla toda la página.

El enfoque híbrido también tiene **riesgos**. Aumenta la complejidad de ingeniería (varios modelos que entrenar, versionar y servir), la mezcla requiere normalizar escalas incomparables y ajustar pesos que pueden sobreajustarse a la validación, y es más difícil explicar por qué apareció un título. Por eso Netflix acompaña la combinación con un ciclo riguroso de evaluación *offline* y pruebas A/B.

Nuestro prototipo reproduce esta lección con datos reales. La factorización de matrices, evaluada sola, ordena mal el top-10 (`NDCG@10 = 0,0914`), e Item-KNN solo llega a `0,1706`. Sin embargo, al mezclarlos con pesos `0,5/0,5` sobre puntajes normalizados por usuario, el híbrido sube a `0,1827`, un 7,1 % por encima del mejor componente. Un modelo débil por sí solo aporta información complementaria dentro de la mezcla: es exactamente el argumento del caso.

---

## 2. Parte A. A5: ¿Qué significa «aprender a clasificar» y por qué se mezcla con popularidad?

«Aprender a clasificar» (*learning to rank*) significa cambiar la pregunta que se le hace al modelo. Ya no se busca estimar con precisión cuántas estrellas daría un usuario a cada película, sino **ordenar** el catálogo para que lo que el usuario realmente elegirá quede en las primeras posiciones. Netflix trata el top-N como un problema de clasificación porque el usuario solo ve unas pocas filas y unos pocos títulos por fila: lo que importa es acertar arriba de la lista, no predecir bien la calificación de la película número 3 000. Por eso las funciones objetivo y las métricas pasan del `RMSE` a medidas de ranking como `NDCG`, que premian más un acierto en la posición 1 que en la 10.

Nuestros experimentos muestran por qué ese cambio es necesario. La factorización de matrices y Item-KNN tienen un error de calificación casi idéntico en los pares conocidos (`RMSE` de 0,8701 y 0,8672), pero en ranking Item-KNN casi duplica a la factorización (`NDCG@10` de 0,1706 frente a 0,0914). Además, dentro del mismo Item-KNN, el número de vecinos que minimiza el `RMSE` (`k = 200`) no es el que maximiza el `NDCG@10` (`k = 100`). Optimizar estrellas y optimizar el top-10 son problemas distintos.

La mezcla con **popularidad** responde a que la relevancia personal no es la única señal que explica lo que se elige. Lo popular genera confianza, conversación social y, sobre todo, refleja el momento: qué se estrenó, qué está en tendencia. En nuestros datos la popularidad de los últimos 30 días es una línea base durísima (`NDCG@10 = 0,1749`, mejor que Item-KNN solo), porque el modelo se entrena con el pasado y se evalúa en un periodo posterior. Cuando el re-ranking combina el híbrido con esa popularidad (`α = 0,4`, `β = 0,6`), el `NDCG@10` sube a `0,1926`. Hay que vigilar el costo: la cobertura del catálogo cae del 7,5 % al 4,1 %, el riesgo de sesgo de popularidad que el caso advierte.

---

## 3. Parte A. A8: Netflix frente a YouTube: ¿por qué entornos distintos llevan a elecciones técnicas distintas?

Netflix y YouTube recomiendan video, pero operan en entornos muy diferentes. Netflix tiene un **catálogo curado y relativamente estable** (miles de títulos con licencia o producción propia), sesiones largas y decisiones de alto costo para el usuario: elegir una película de dos horas o comprometerse con una serie. Su problema central es exponer bien un catálogo limitado y aprovechar cada título; por eso invierte en modelos de gusto a largo plazo, en el orden de las filas de la página y en la presentación (incluida la imagen de cada título).

YouTube, en cambio, enfrenta un **catálogo gigantesco y en crecimiento constante** (cientos de horas de video subidas por minuto), contenido efímero, videos cortos y señales implícitas masivas (clics, tiempo de visualización, abandonos). Esa escala obliga a una arquitectura en dos etapas: generación de candidatos muy eficiente sobre millones de videos y luego un modelo de ranking más fino sobre unos cientos. También le da un peso enorme a la **frescura**: un video nuevo debe poder recomendarse en horas, no en semanas. Su función objetivo se apoya en el tiempo de visualización y la satisfacción, no en calificaciones explícitas.

Las elecciones técnicas difieren porque cambian la escala, la vida útil del contenido y el costo de equivocarse: con un catálogo pequeño y estable conviene modelar el gusto con profundidad y optimizar la página completa; con un catálogo infinito y cambiante, la prioridad es la eficiencia y la frescura. Nuestro prototipo está más cerca del entorno de Netflix (unas 20 000 películas tras filtrar), aunque la partición temporal revela un rasgo «tipo YouTube»: la popularidad reciente de 30 días gana a la histórica por un 83 %, señal de que incluso en películas la frescura importa.

---

## 4. Parte C. Modelado y justificación de hiperparámetros

### C.0 Protocolo común

Los cinco modelos se implementan en `src/models.py` con una interfaz común (`BaseRecommender`): `fit()`, `recommend()` (columnas `userId`, `movieId`, `score`, `rank`, sin películas ya vistas) y, cuando aplica, `predict_ratings()` acotado a `[0,5; 5,0]`. Todo el ajuste se hizo **entrenando en `train_sub` (hasta el 22-10-2015) y midiendo en `val` (22-10-2015 a 01-09-2018)**; `test` nunca se cargó. Para el ranking se evalúan los 5 781 usuarios presentes en `train_sub` con al menos una calificación `>= 4` en `val`. El criterio de elección es el máximo `NDCG@10`; se reporta su error estándar entre usuarios y, ante empates dentro de ese margen, se prefiere la opción más simple. Para trabajar con `ml-32m` en memoria: matrices `scipy.sparse`, similitudes calculadas por bloques y puntajes por lotes de usuarios. El pico de RAM fue de unos 4–5 GB y el notebook completo corre en unos 6 minutos.

Los usuarios y películas sin historial (89 % de los pares de `val`) reciben un *fallback* explícito: top de popularidad para el ranking y línea base de sesgos para la calificación.

### C.1 Línea base por popularidad

Recomienda el mismo top-10 a todos. Se compararon el conteo histórico, el promedio bayesiano con 100 votos mínimos y el conteo reciente con ventanas de 30 a 730 días (Figura 5a).

| Variante | `NDCG@10` | `Precision@10` |
| :--- | :---: | :---: |
| Conteo histórico | 0,0958 | 0,0819 |
| Promedio bayesiano (`m = 100`) | 0,0776 | 0,0619 |
| **Conteo últimos 30 días** | **0,1749** | **0,1578** |
| Conteo últimos 365 días | 0,1577 | 0,1395 |

**Elección:** popularidad de los últimos 30 días. Con partición temporal, lo que se califica después del corte se parece a lo que está de moda justo antes del corte, no a los éxitos de los años noventa. El rendimiento cae de forma monótona al ampliar la ventana.

### C.2 Item-KNN

Similitud **coseno ajustada** entre películas, calculada sobre los residuos `r_ui − (μ + b_u + b_i)` para que dos títulos no parezcan similares solo por ser populares o por tener usuarios generosos. Se añade un *shrinkage* `n_ij / (n_ij + λ)` que castiga las similitudes con pocos usuarios en común. De cada película se guardan solo sus `k` vecinos más parecidos (matriz dispersa). Para el ranking se suman las similitudes con las películas que el usuario calificó con 4 o más; para la calificación se usa la fórmula clásica de vecindario sobre los residuos.

Se probaron `k ∈ {10, 20, 50, 100, 200}` y `λ ∈ {0, 25, 100}` (Figura 5b). El `NDCG@10` crece hasta `k = 100` y se estanca después; el *shrinkage* aporta una mejora estable (con `k = 100`: 0,1646 sin *shrinkage* frente a 0,1706 con `λ = 100`). **Elección: `k = 100`, `λ = 100`** (`NDCG@10 = 0,1706 ± 0,0028`; `RMSE` en pares conocidos 0,8672). El `RMSE` sigue bajando hasta `k = 200` (0,8584): el `k` óptimo depende de la métrica.

### C.3 Factorización de matrices

`r̂_ui = μ + b_u + b_i + p_u · q_i`. Primero se estiman sesgos regularizados por mínimos cuadrados alternos; luego `TruncatedSVD` (semilla 42) factoriza la matriz dispersa de residuos. Las celdas vacías valen 0, lo que equivale a suponer la línea base cuando no hay evidencia. Se probaron `f ∈ {5, 10, 20, 50, 100, 200}` más la línea base sola, `f = 0` (Figura 5c).

| `f` | `RMSE` en caliente | `NDCG@10` | Varianza explicada |
| :---: | :---: | :---: | :---: |
| 0 (solo sesgos) | 0,8818 | 0,0596 | — |
| 20 | 0,8726 | 0,0885 | 8,9 % |
| **100** | **0,8701** | **0,0914** | 21,9 % |
| 200 | 0,8701 | 0,0849 | 31,7 % |

**Elección: `f = 100`**, óptimo en ambas métricas. Con más factores el `RMSE` deja de mejorar y el ranking empeora, porque los componentes adicionales modelan ruido. El hallazgo importante es que la factorización predice calificaciones tan bien como Item-KNN, pero rankea mucho peor: ordenar por calificación predicha favorece películas con sesgo alto (muy bien valoradas) que el usuario no necesariamente verá ahora.

### C.4 Modelo híbrido

Para cada usuario se toman como candidatos la unión del top-200 de Item-KNN y de la factorización. Cada puntaje se **normaliza min-max por usuario** dentro de esos candidatos, porque Item-KNN suma similitudes en una escala arbitraria y la factorización predice estrellas; sin normalizar, el peso efectivo lo decidiría la escala. Después se combina `w_knn · knn + w_mf · mf` con `w_knn + w_mf = 1` (Figura 5d).

**Elección: `w_knn = 0,5`, `w_mf = 0,5`**, con `NDCG@10 = 0,1827`: +7,1 % sobre Item-KNN solo y el primer modelo personalizado que supera la popularidad reciente. La curva es plana entre 0,4 y 0,7, así que la elección es robusta.

### C.5 Re-ranking con popularidad y contexto

Sobre el pool de 100 candidatos del híbrido se calcula `score = α · modelo + β · popularidad + γ · afinidad_contextual` (cada término normalizado min-max por usuario, con `α + β + γ = 1`). La popularidad es el logaritmo del conteo de los últimos 30 días. La afinidad contextual es el gusto del usuario por los géneros de cada película **en su franja horaria**, aprendido en `train_sub` a partir de sus calificaciones positivas y suavizado con la distribución global de la franja (`m = 10`). Se recorrieron las 66 combinaciones con paso 0,1 (Figura 5e).

| Configuración | `NDCG@10` | Cobertura |
| :--- | :---: | :---: |
| Solo híbrido (`α = 1`) | 0,1827 | 7,5 % |
| **Híbrido + popularidad (`α = 0,4`, `β = 0,6`, `γ = 0`)** | **0,1926** | 4,1 % |
| Híbrido + contexto (`α = 0,9`, `γ = 0,1`) | 0,1822 | 7,6 % |
| Los tres (`α = 0,3`, `β = 0,6`, `γ = 0,1`) | 0,1919 | 3,6 % |

**Elección: `α = 0,4`, `β = 0,6`, `γ = 0`.** La popularidad aporta toda la mejora (+5,4 % sobre el híbrido), porque le da al modelo, entrenado con el pasado, la noción de qué está en tendencia; el costo es menor diversidad. La afinidad contextual no mejora la precisión: `γ = 0,1` queda empatado dentro del ruido y `γ ≥ 0,4` la deteriora con fuerza. Es coherente con la Parte B: la franja horaria apenas cambia la calificación media (0,022 estrellas), los `timestamp` están en UTC y no en la hora local, y la afinidad por género se parece al gusto general del usuario, que el híbrido ya captura. Lo reportamos como un **resultado negativo honesto**. Si el equipo quiere conservar una señal contextual en la página de inicio, `γ = 0,1` es una alternativa equivalente en precisión.

### C.6 Resumen

| Modelo | Hiperparámetros | `NDCG@10` val | `Precision@10` | `Recall@10` |
| :--- | :--- | :---: | :---: | :---: |
| Popularidad | últimos 30 días | 0,1749 | 0,1578 | 0,0613 |
| Item-KNN | `k = 100`, `λ = 100` | 0,1706 | 0,1517 | 0,0509 |
| Factorización | `f = 100` | 0,0914 | 0,0717 | 0,0259 |
| Híbrido | `w_knn = w_mf = 0,5` | 0,1827 | 0,1615 | 0,0583 |
| Re-ranking | `α = 0,4`, `β = 0,6`, `γ = 0` | 0,1926 | 0,1709 | 0,0629 |

**Limitaciones a declarar:** (i) los pesos se eligieron en un único periodo de validación y pueden no transferirse exactamente a `test`; (ii) la factorización por SVD trata las celdas vacías como «igual a la línea base», una simplificación frente a ALS o a modelos implícitos; (iii) el contexto horario está en UTC; (iv) la mejora en precisión del re-ranking reduce la diversidad.

---

## Registro para el anexo de uso de IA

| Integrante | Herramienta / agente | Fecha | Parte o archivo | Qué se hizo con IA | Cómo se verificó o modificó |
| :--- | :--- | :--- | :--- | :--- | :--- |
| I1 | Claude Code (Claude Opus 5.5) | 2026-12-12 | `src/models.py`, `notebooks/02_experimentos.ipynb`, `report/borrador_I1.md` | Implementación de los 5 modelos, grilla de hiperparámetros, figura y borrador del informe | Pruebas del contrato (columnas, sin vistos, sin duplicados, *fallback*), fórmula de Item-KNN comparada con un cálculo a mano, métricas validadas con un ejemplo manual, ejecución completa reproducible dos veces con resultados idénticos. *[Completar: revisión y reescritura propia]* |
