# Aportes de I2 al informe: A2, A3, A7, Parte D y Parte E

**Integrante:** López Llaja Abel Ricardo (I2 · Evaluación, Página de Inicio e Integración)  
**Archivos de respaldo:** `src/metrics.py`, `src/homepage.py`, `notebooks/03_caso_netflix.ipynb`, `outputs/tables/tab03_comparacion_modelos.csv`, `outputs/tables/tab04_homepage_alto.csv`, `outputs/tables/tab04_homepage_moderado.csv`, `outputs/tables/tab04_homepage_bajo.csv`, `outputs/figures/fig06_comparacion_metricas.png`  
**Nota de transparencia:** este borrador se estructuró con apoyo de un agente de IA a partir de los resultados ejecutados en Colab. Las respuestas conceptuales (A2, A3, A7) deben revisarse y reescribirse con palabras propias antes de la maquetación final del PDF, conforme a la sección 7 de la guía. Todas las cifras citadas corresponden a la evaluación final sobre `test` (`n_eval_users = 7 642`) y coinciden exactamente con `outputs/tables/`.

---

## 1. Parte A — A2. «Todo es una recomendación» y análisis de la Figura 2

Netflix resume su arquitectura de producto con la frase **«todo es una recomendación»** porque en su plataforma prácticamente ningún bloque de la pantalla principal es estático ni idéntico para todos los suscriptores. En lugar de ofrecer una única lista gigante de películas ordenadas de mejor a peor, la página de inicio se descompone en decenas de **filas (carruseles) top-N**, donde cada fila responde a una intención distinta del usuario y está alimentada por un motor de recomendación especializado (Amatriain y Basilico, 2015).

Al observar la **Figura 2** del caso de estudio, se identifican varios tipos característicos de filas, cada uno impulsado por señales de datos específicas:

| Tipo de fila en la página de inicio | Propósito de negocio | Señales de datos que la alimentan |
| :--- | :--- | :--- |
| **Mejores selecciones (*Top Picks*)** | Mostrar la selección top-N más personalizada para el usuario en ese momento. | Historial completo de reproducciones y valoraciones implícitas, modelos híbridos (filtrado colaborativo + factorización + re-ranking), contexto de sesión. |
| **Seguir viendo (*Continue Watching*)** | Facilitar la retención inmediata y la finalización de series o películas interrumpidas. | Progreso de visualización (% visto, último episodio/minuto), recencia de la sesión, dispositivo y perfil activo de la cuenta. |
| **Filas de género o microgénero** (p. ej., ciencia ficción y fantasía televisiva) | Explotar afinidades temáticas específicas y dar explicabilidad al usuario («porque viste…»). | Metadatos de género/etiquetas del catálogo cruzados con el historial positivo del usuario y similitud ítem-ítem. |
| **Populares / Tendencias** | Generar confianza social, reducir fricción en decisiones rápidas y cubrir el arranque en frío. | Volumen reciente de reproducciones por región/cohorte, tasas de finalización y tendencias de corto plazo. |
| **Novedades y Originales de Netflix** | Promover frescura del catálogo y rentabilizar estrenos o producciones propias. | Fecha de incorporación/estreno en el catálogo, popularidad inicial temprana y afinidad estimada mediante contenido/metadatos. |

En nuestro prototipo sobre MovieLens 32M podemos replicar cuatro de estas familias (*Mejores selecciones*, *Populares*, *Su género favorito* y *Novedades*), pero **no** *Seguir viendo* porque el dataset carece de registros de progreso de visualización.

---

## 2. Parte A — A3. Optimización de toda la página (Figura 3) y límites de un predictor aislado

Cuando decenas de recomendadores especializados compiten por aparecer en la misma pantalla —como se observa en la **Figura 3** del caso (*Reality TV*, *Popular en Netflix*, *Novedades*)—, surgen dos problemas de producto que un modelo de predicción individual no puede resolver por sí solo:

1. **Repetición de títulos entre filas (deduplicación global):** un estreno reciente y popular del género favorito del usuario tiene altas probabilidades de salir simultáneamente en *Mejores selecciones*, *Populares*, *Novedades* y la fila de su género. Si cada fila opera de manera independiente, la pantalla se llena de duplicados, desperdiciando espacio visual valioso y reduciendo la sensación de amplitud del catálogo.
2. **Orden de las filas y selección de *widgets*:** el usuario presta mucha más atención a las filas superiores y a los primeros elementos de la izquierda. Decidir qué fila colocar primero depende del perfil y del momento: un usuario con amplio historial se beneficia de ver *Mejores selecciones* o su género favorito arriba, mientras que un usuario nuevo o en una sesión exploratoria responde mejor si *Populares* o *Novedades* encabezan la pantalla.

**¿Por qué no basta un buen modelo de predicción?** Porque un predictor tradicional optimiza cada ítem de forma aislada (`score(u, i)`), ignorando la interacción entre múltiples listas, la diversidad temática de la pantalla, la fatiga visual y la economía de atención del usuario. La **optimización de toda la página** (*whole-page optimization*) desplaza el foco desde el acierto puntual hacia la utilidad conjunta de la composición completa de filas y títulos, un reto que Netflix comparte con plataformas como Amazon.

---

## 3. Parte A — A7. El procedimiento «fuera de línea–en línea» (*offline–online*)

Netflix articula la mejora continua de sus algoritmos en un ciclo de dos fases complementarias (Amatriain y Basilico, 2015):

1. **Fase fuera de línea (*offline*):** utiliza datos históricos recolectados en el pasado y particiones temporales para entrenar, ajustar hiperparámetros y comparar decenas de modelos candidatos con métricas automáticas (`RMSE`, `MAE`, `Precision@K`, `Recall@K`, `NDCG@K`, cobertura). Su papel es actuar como **primer filtro rápido y barato**: permite descartar ideas débiles sin afectar la experiencia de usuarios reales ni consumir tráfico de producción. Sin embargo, tiene una limitación estructural: los datos históricos están sesgados por lo que el sistema anterior mostró y no miden compromiso real (tiempo reproducido, retención o abandono).
2. **Fase en línea (*online* — pruebas A/B):** los pocos candidatos que superan el filtro offline se despliegan en producción frente a un grupo de control asignando usuarios aleatoriamente. Aquí se evalúa el impacto causal sobre métricas reales de negocio (horas reproducidas, finalización de títulos, retención de suscriptores) vigilando métricas de guarda (latencia, cancelaciones, diversidad).

El procedimiento es **cíclico**: las pruebas en línea no solo validan qué modelo pasa a producción, sino que generan nueva telemetría real (clics, reproducciones, dispositivo, abandonos) que realimenta la siguiente generación de experimentos fuera de línea.

---

## 4. Parte D. Evaluación offline en `test` y diseño de prueba A/B

### D.1 Protocolo de evaluación en `test`

Todos los modelos entrenados sobre `train` completo (25 378 087 interacciones hasta el `2018-09-01`, 169 848 usuarios y 20 952 películas) con los hiperparámetros fijados por I1 en `outputs/tables/best_params.json` fueron evaluados una única vez sobre `test` (6 344 522 interacciones del `2018-09-01` al `2023-10-13`, sin fuga de datos):

- **Ranking Top-10 (`Precision@10`, `Recall@10`, `NDCG@10`, error estándar `NDCG@10_ee` y `catalog_coverage`):** se evaluaron los **7 642 usuarios** presentes en `train` con al menos una calificación positiva (`rating >= 4.0`) en `test`, excluyendo los títulos ya calificados en `train` y usando ganancia binaria con descuento `1 / log2(rank + 1)`.
- **Error de calificación (`RMSE` y `MAE`):** calculado únicamente en los modelos con `supports_rating_prediction = True` (`Item-KNN` y `Factorización SVD`), reportando tanto el error **global** sobre los 6 344 522 pares de `test` (donde el 88,03 % es arranque en frío cubierto por *fallback*) como el error **en caliente** sobre los 759 411 pares (11,97 %) con usuario y película conocidos en `train`.
- **Verificación unitaria:** antes de evaluar sobre `ml-32m`, `src/metrics.py` aprobó `run_metrics_self_test()` verificando con valores calculados a mano todas las fórmulas (`RMSE`, `MAE`, `Precision@4`, `Recall@4`, `NDCG@4`, `NDCG@4_ee` y cobertura).

### D.2 Tabla comparativa final en `test`

Fuente: `outputs/tables/tab03_comparacion_modelos.csv` y `outputs/figures/fig06_comparacion_metricas.png`.

| Modelo | `RMSE` global | `MAE` global | `RMSE` caliente | `MAE` caliente | `Precision@10` | `Recall@10` | `NDCG@10` (± EE) | Cobertura catálogo |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Popularidad (`reciente_30d`) | — | — | — | — | 0,1434 | 0,0532 | 0,1572 ± 0,0023 | 1,08 % |
| Item-KNN (`k = 100, λ = 100`) | **0,9617** | **0,7303** | **0,8480** | **0,6176** | 0,1578 | 0,0478 | 0,1781 ± 0,0026 | **9,51 %** |
| Factorización SVD (`f = 100`) | 0,9622 | 0,7317 | 0,8524 | 0,6295 | 0,0637 | 0,0211 | 0,0690 ± 0,0015 | 2,34 % |
| Híbrido (`w_knn = 0,5, w_mf = 0,5`) | — | — | — | — | 0,1674 | 0,0527 | 0,1894 ± 0,0027 | 7,47 % |
| **Re-ranking (`α = 0,4, β = 0,6, γ = 0,0`)** | — | — | — | — | **0,1783** | **0,0590** | **0,2023 ± 0,0028** | 4,28 % |

*Nota: `n_eval_users = 7 642` para ranking; `n_rating_pairs = 6 344 522` (`759 411` en caliente) para `RMSE`/`MAE`.*

![Figura 6](fig06_comparacion_metricas.png)

**Figura 6.** Evaluación final en `test`: (a) error de predicción de calificación global y en pares en caliente para Item-KNN y Factorización SVD; (b) desempeño de ranking Top-10 (`Precision@10`, `Recall@10` y `NDCG@10` con IC 95 %) para los cinco modelos sobre `n = 7 642` usuarios. Fuente: MovieLens 32M; elaboración propia.

### D.3 Análisis de los resultados

1. **¿Los modelos quedan ordenados igual según `RMSE` que según métricas de ranking?**  
   Aunque `Item-KNN` aventaja ligeramente a `Factorización SVD` en ambas familias, **la diferencia entre métricas evidencia que predecir estrellas y ordenar el top-10 son problemas muy distintos**. En error de calificación ambos modelos quedan prácticamente empatados: `RMSE` global de `0,9617` frente a `0,9622` (una brecha mínima de `0,0005` estrellas, dominada por el *fallback* de arranque en frío) y `RMSE` en caliente de `0,8480` frente a `0,8524` (`0,0044` estrellas). Sin embargo, en ranking `Item-KNN` logra **2,58 veces más `NDCG@10`** (`0,1781` vs. `0,0690`) y **2,48 veces más `Precision@10`** (`0,1578` vs. `0,0637`). Además, en `Recall@10` la popularidad reciente (`0,0532`) supera incluso a `Item-KNN` (`0,0478`) y al `Híbrido` (`0,0527`), lo cual confirma la lección central del caso Netflix: optimizar el `RMSE` no identifica qué modelo construye la mejor lista top-10.

2. **¿Qué tan difícil es superar la línea base de popularidad?**  
   La popularidad de los últimos 30 días establece un umbral notablemente alto (`Precision@10 = 0,1434`, `Recall@10 = 0,0532`, `NDCG@10 = 0,1572 ± 0,0023`), consecuencia directa de la cola larga (el 10 % de las películas concentra el 79,0 % de las calificaciones en la Parte B) y del sesgo de tendencia inmediato al corte temporal. `Factorización SVD` queda muy por debajo (`0,0690`), y aunque `Item-KNN` la supera en `NDCG@10` (+13,3 %) y `Precision@10` (+10,1 %), no logra vencerla en `Recall@10`. No obstante, el precio de la popularidad es extremo en experiencia de catálogo: solo recomienda el **1,08 %** de las películas disponibles en `train` (≈ 227 de 20 952 títulos), frente al **9,51 %** de `Item-KNN`.

3. **¿Qué aportan el modelo híbrido y el re-ranking contextual?**  
   - **Híbrido (`0,5 / 0,5`):** pese a que `SVD` obtiene un ranking individual débil (`0,0690`), aporta estructura latente global complementaria al combinarse con `Item-KNN` sobre puntajes normalizados min-max por usuario. El híbrido eleva `NDCG@10` a **`0,1894 ± 0,0027`** (**+6,3 %** sobre `Item-KNN`, más de 4 errores estándar) y `Precision@10` a **`0,1674`** (+6,0 %), manteniendo una cobertura sólida del **7,47 %**.
   - **Re-ranking (`α = 0,4, β = 0,6, γ = 0,0`):** al reordenar el pool de 100 candidatos del híbrido incorporando popularidad reciente, gana en **todas** las métricas de ranking: **`NDCG@10 = 0,2023 ± 0,0028`** (**+6,8 %** sobre el híbrido y **+28,7 %** sobre popularidad), **`Precision@10 = 0,1783`** y **`Recall@10 = 0,0590`**. El costo es la reducción de cobertura del **7,47 % al 4,28 %** (aun así casi 4 veces superior a popularidad), ilustrando el compromiso real entre relevancia inmediata y diversidad.
   - **Diagnóstico de la señal horaria en `test` (`γ = 0,10`):** al evaluar de manera diagnóstica `α = 0,30, β = 0,60, γ = 0,10` sobre `test`, se obtiene `NDCG@10 = 0,2034 ± 0,0027` frente a `0,2023 ± 0,0028` (+0,0011, dentro de 1 error estándar y estadísticamente indistinguible) mientras la cobertura cae a `3,87 %`. Esto ratifica el resultado negativo honesto hallado por I1 en validación: con `timestamp` en UTC (no hora local) y afinidad aproximada solo por género, la franja horaria aporta señal marginal sobre el híbrido + popularidad reciente.

### D.4 Diseño conceptual de prueba A/B en línea (sin ejecución)

Para trasladar el modelo ganador offline (`Re-ranking` sobre el híbrido) a producción siguiendo el ciclo *offline–online* de Netflix, se diseña el siguiente experimento controlado:

- **Grupos y asignación:** **Control (A):** modelo `Híbrido` puro (sin re-ranking por popularidad, o sistema vigente en producción). **Tratamiento (B):** `Re-ranking` ganador (`α = 0,4, β = 0,6`). La asignación es **50 % / 50 % aleatorizada a nivel de usuario/perfil**, estratificada por nivel de actividad histórica (alto, moderado, bajo) para equilibrar varianza y garantizar coherencia visual durante todo el experimento.
- **Hipótesis:**
  - $H_0$: no existe diferencia en la métrica principal de compromiso entre el tratamiento y el control ($\mu_B = \mu_A$).
  - $H_1$: existe una diferencia estadísticamente significativa en la métrica principal ($\mu_B \neq \mu_A$, prueba bilateral para detectar mejoras o regresiones).
- **Métrica principal (OEC):** **tasa de reproducciones efectivas por sesión** (reproducciones de al menos 5 minutos iniciadas desde la página de inicio) o **horas reproducidas efectivas por usuario activo**, que miden satisfacción real más allá del clic superficial.
- **Métricas de guarda (*guardrails*):** (1) latencia P95 de armado de la página de inicio, (2) tasa de abandono temprano (*bounce* o cierre en < 2 min), (3) **cobertura/diversidad efectiva de títulos reproducidos** (crítica para controlar la caída de cobertura observada en `tab03`), y (4) tasa de cancelaciones o errores del servicio.
- **Tamaño muestral y duración estimados:** asumiendo $\alpha = 0,05$, potencia $1 - \beta = 0,80$, tasa base de reproducción efectiva $p_0 = 20\,\%$ y un efecto mínimo detectable (MDE) relativo de $+2\,\%$ ($p_1 = 20,4\,\%$), la aproximación normal de dos proporciones requiere del orden de **158 000 usuarios por brazo** ($\approx 316\,000$ totales). Se fija una **duración mínima de 14 días completos** (dos ciclos semanales) para capturar la estacionalidad entre semana y fin de semana (confirmada en la Parte B) y amortiguar picos transitorios.
- **Riesgos y mitigaciones:**
  1. *Efecto novedad:* analizar por separado los primeros 2–3 días y comprobar convergencia al cierre de la segunda semana.
  2. *Contaminación por cuentas compartidas:* en hogares con varios dispositivos, aleatorizar a nivel de cuenta o monitorear el uso cruzado de perfiles.
  3. *Sesgo de popularidad y bucles de retroalimentación:* condicionar el lanzamiento a que la cobertura efectiva de títulos reproducidos no caiga por debajo de un piso de guarda.
  4. *Detención prematura (peeking):* fijar tamaño muestral y horizonte antes del arranque (o emplear pruebas secuenciales válidas).
- **Conexión *offline–online*:** la evaluación offline (`tab03`) filtró cinco familias de algoritmos y docenas de hiperparámetros sin exponer a ningún usuario a modelos pobres como SVD aislado; la prueba A/B en línea valida causalmente si el aumento en `NDCG@10` (+6,8 %) se traduce en mayor consumo real sin degradar la diversidad.

---

## 5. Parte E. Página de inicio (optimización de toda la página)

### E.1 Selección de 3 perfiles reales en `train`

Se seleccionaron tres usuarios reales de `train` con semilla `RANDOM_SEED = 42` y umbrales cuantitativos explícitos sobre el conteo de interacciones históricas:

| Perfil | `userId` | Calificaciones en `train` | Positivos (`≥ 4,0`) | Media | Percentil actividad | Franja frecuente | Género favorito | Criterio cuantitativo |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **Alto** | `17772` | 759 | 311 | 3,121 | P97,3 | `manana` | Drama | `actividad >= P90 (346)` |
| **Moderado** | `155923` | 53 | 22 | 3,226 | P40,6 | `madrugada` | Drama | `P40 (53) <= actividad <= P60 (95)` |
| **Bajo** | `131763` | 24 | 12 | 3,625 | P10,6 | `tarde` | Drama | `actividad <= P25 (35)` |

### E.2 Armado de 4 filas × 10 películas sin duplicados ni fuga temporal

Para cada perfil se construyeron **4 filas de 10 películas** (40 títulos por página) mediante `src/homepage.py`, alimentando *Mejores selecciones* con el modelo ganador (`Re-ranking`), *Populares* con la popularidad reciente de 30 días en `train`, *Su género favorito* con el género dominante en los positivos históricos del usuario y *Novedades* con los estrenos más recientes presentes en `train` (hasta septiembre de 2018) con buen respaldo de calificaciones. En los tres perfiles pasaron todas las validaciones (`validate_no_duplicates` y `validate_homepage_constraints`): **0 películas repetidas entre filas**, **0 títulos ya vistos en `train`** y **0 estrenos posteriores al corte de 2018**.

Resumen del **Top-5 por fila** (tablas completas de 40 títulos en `outputs/tables/tab04_homepage_{alto,moderado,bajo}.csv`):

#### Perfil Alto (`userId = 17772`) — Orden: *Mejores selecciones → Su género favorito (Drama) → Novedades → Populares*

| Orden y fila | Top-5 películas recomendadas (de 10) |
| :--- | :--- |
| **1. Mejores selecciones** | *Dr. Strangelove* (1964), *Chinatown* (1974), *A Clockwork Orange* (1971), *The Godfather: Part II* (1974), *Pulp Fiction* (1994) |
| **2. Su género favorito (Drama)** | *Eternal Sunshine of the Spotless Mind* (2004), *12 Angry Men* (1957), *Crouching Tiger, Hidden Dragon* (2000), *The Royal Tenenbaums* (2001), *To Kill a Mockingbird* (1962) |
| **3. Novedades** | *Avengers: Infinity War - Part I* (2018), *Deadpool 2* (2018), *Incredibles 2* (2018), *Mission: Impossible - Fallout* (2018), *Isle of Dogs* (2018) |
| **4. Populares** | *The Matrix* (1999), *The Dark Knight* (2008), *LOTR: The Return of the King* (2003), *LOTR: The Two Towers* (2002), *Interstellar* (2014) |

#### Perfil Moderado (`userId = 155923`) — Orden: *Mejores selecciones → Populares → Su género favorito (Drama) → Novedades*

| Orden y fila | Top-5 películas recomendadas (de 10) |
| :--- | :--- |
| **1. Mejores selecciones** | *The Godfather: Part II* (1974), *Pulp Fiction* (1994), *Goodfellas* (1990), *Reservoir Dogs* (1992), *The Usual Suspects* (1995) |
| **2. Populares** | *Avengers: Infinity War - Part I* (2018), *The Matrix* (1999), *Deadpool 2* (2018), *Inception* (2010), *The Dark Knight* (2008) |
| **3. Su género favorito (Drama)** | *American Beauty* (1999), *Apocalypse Now* (1979), *A Clockwork Orange* (1971), *Full Metal Jacket* (1987), *No Country for Old Men* (2007) |
| **4. Novedades** | *Incredibles 2* (2018), *Mission: Impossible - Fallout* (2018), *Isle of Dogs* (2018), *A Quiet Place* (2018), *Ant-Man and the Wasp* (2018) |

#### Perfil Bajo (`userId = 131763`) — Orden: *Populares → Novedades → Mejores selecciones → Su género favorito (Drama)*

| Orden y fila | Top-5 películas recomendadas (de 10) |
| :--- | :--- |
| **1. Populares** | *Avengers: Infinity War - Part I* (2018), *The Shawshank Redemption* (1994), *Deadpool 2* (2018), *Inception* (2010), *The Dark Knight* (2008) |
| **2. Novedades** | *Incredibles 2* (2018), *Mission: Impossible - Fallout* (2018), *Isle of Dogs* (2018), *A Quiet Place* (2018), *Ant-Man and the Wasp* (2018) |
| **3. Mejores selecciones** | *Memento* (2000), *Schindler's List* (1993), *The Godfather* (1972), *American History X* (1998), *The Usual Suspects* (1995) |
| **4. Su género favorito (Drama)** | *Up* (2009), *City of God* (2002), *The Godfather: Part II* (1974), *Good Will Hunting* (1997), *Moon* (2009) |

*Evidencia de deduplicación priorizada:* nótese cómo en el perfil **Alto**, donde *Novedades* precede a *Populares*, *Avengers: Infinity War (2018)* y *Deadpool 2 (2018)* aparecen en *Novedades* y se excluyen de *Populares*; en cambio, en los perfiles **Moderado** y **Bajo**, donde *Populares* tiene mayor prioridad, ambos títulos ocupan los primeros puestos de *Populares* y *Novedades* los omite automáticamente, iniciando con *Incredibles 2 (2018)*.

### E.3 Justificación del orden de filas por perfil

- **Perfil alto (`17772`):** con 759 calificaciones (311 positivas), la señal colaborativa y de género tiene alta precisión y captura un gusto marcadamente cinéfilo (clásicos y thriller/drama). Por ello conviene colocar arriba las dos filas más personalizadas (*Mejores selecciones* y *Su género favorito*), seguidas de *Novedades* para mantener frescura y *Populares* al final como respaldo.
- **Perfil moderado (`155923`):** con 53 interacciones, el modelo ya identifica preferencias claras (cine criminal/drama), pero colocar *Populares* en segundo lugar ofrece un ancla inmediata de confianza social antes de profundizar en *Su género favorito* y *Novedades*.
- **Perfil bajo (`131763`):** con apenas 24 calificaciones (12 positivas), se encuentra próximo al arranque en frío y las estimaciones colaborativas tienen mayor varianza. Priorizar *Populares* y *Novedades* en la zona más visible reduce el riesgo de una mala primera impresión mientras se acumula señal suficiente para las filas personalizadas.

### E.4 Reflexión: ¿qué cambiaría si existiera la variable *dispositivo*?

MovieLens 32M no registra el **dispositivo de acceso** ni el **progreso de visualización**. Si el dispositivo estuviera disponible, transformaría tanto el **re-ranking** como la **optimización de toda la página**:

1. **Televisor inteligente (Smart TV):** asociado a sesiones largas, vespertinas/nocturnas y con frecuencia grupales o familiares. El sistema elevaría películas de mayor duración, estrenos de gran producción y dramas densos, además de aprovechar pantallas amplias donde el usuario explora más ítems por fila.
2. **Teléfono móvil:** vinculado a sesiones breves en movilidad y espacio vertical muy limitado. Tendrían mayor peso contenidos cortos o ligeros y el orden de las dos primeras filas sería decisivo, ya que casi toda la interacción ocurre sin hacer *scroll* profundo.
3. **Tableta (uso infantil frecuente en cuentas compartidas):** permitiría desambiguar a la persona detrás de una misma cuenta, promoviendo filas de `Animation`/`Children` y filtrando contenido adulto en la tableta sin distorsionar las recomendaciones del televisor del adulto.

---

## 6. Registro para el anexo de uso de IA

| Integrante | Herramienta / agente | Fecha | Parte o archivo | Qué se hizo con IA | Cómo se verificó o modificó |
| :--- | :--- | :--- | :--- | :--- | :--- |
| I2 | Antigravity (Gemini) | 2026-12-13 | `src/metrics.py`, `src/homepage.py`, `notebooks/03_caso_netflix.ipynb`, `report/borrador_I2.md` | Implementación de métricas offline (error global y en caliente, ranking top-10 con EE y cobertura), armado y validación sin duplicados de páginas de inicio, notebook integrado con optimización de RAM (`int32`, `float32`, `category`) y borrador de informe | Validación con pruebas unitarias manuales (`run_metrics_self_test`), verificación de paridad numérica (`1e-12`) frente a la fórmula de I1, ejecución completa de principio a fin en Google Colab sobre `ml-32m` (`7 642` usuarios), aserciones de cero duplicados/vistos/fuga temporal y verificación de cifras en `outputs/tables/`. *[Completar: revisión y reescritura propia de A2, A3 y A7]* |
