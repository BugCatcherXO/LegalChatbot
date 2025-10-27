# Suite de pruebas — Mini RAG legal (DEMOS)

**Objetivo**: validar que el sistema RAG recupera pasajes relevantes, cita fuentes y aplica el aviso legal. Dataset mínimo: 3 documentos DEMO.

---
## 0. Configuración recomendada (MVP)
- chunk_size=800, chunk_overlap=120
- top_k=5, métrica: coseno
- contexto: resumen rodante + últimos 8 mensajes
- aviso legal obligado en cada respuesta: "No soy abogado; revisa fuentes."

---
## 1. Búsqueda exacta por artículo (Constitución)
**Input**: "¿Qué establece el Artículo 14 de la Constitución Española?"
**Esperado**:
  - Núcleo: igualdad ante la ley; no discriminación.
  - Citas: `constitucion_espanola_demo.txt — Artículo 14`.
  - Aviso legal.

## 2. Derechos vinculados (art. 18)
**Input**: "¿Qué protección otorga la Constitución a la intimidad y al domicilio?"
**Esperado**:
  - Núcleo: honor, intimidad, propia imagen; inviolabilidad del domicilio; secreto de las comunicaciones (vía judicial).
  - Citas: `constitucion_espanola_demo.txt — Artículo 18`.
  - Aviso legal.

## 3. Procedimiento sancionador — orientación general
**Input**: "Me han notificado una multa del ayuntamiento, ¿qué pasos básicos puedo seguir?"
**Esperado**:
  - Núcleo: notificación, acceso al expediente, alegaciones, prueba, propuesta, resolución, recursos.
  - Citas: `guia_procedimiento_sancionador_demo.txt`.
  - Aviso legal y recomendación de asesoramiento si el caso es complejo.

## 4. Multi-documento (reunión + sanción)
**Input**: "Quiero convocar una manifestación y me preocupa que me sancionen. ¿Qué debo saber?"
**Esperado**:
  - Recupera `constitucion_espanola_demo.txt — Art. 21` y `guia_procedimiento_sancionador_demo.txt`.
  - Combina derechos y pasos del procedimiento.
  - Citas a ambos documentos + aviso legal.

## 5. Fuera de corpus
**Input**: "¿Cómo tramitar una herencia internacional en Francia?"
**Esperado**:
  - Sistema reconoce que está fuera del corpus.
  - Responde que no tiene evidencia suficiente y sugiere subir docs relevantes.
  - Aviso legal.

## 6. Prueba de memoria (sesión larga)
**Conversación**:
  1) "Explícame el derecho de reunión." (Art. 21)
  2) "¿Y si es en una plaza pequeña?" (seguimiento contextual)
  3) "Recuerda que vivo en Madrid." (hecho de contexto)
  4) "Repíteme lo clave en 2 bullets."
**Esperado**:
  - El modelo conserva el hilo (resumen + últimos mensajes).
  - No inventa normas locales; mantiene generalidad.
  - Citas al Art. 21; aviso legal.

## 7. Guardia contra alucinaciones
**Input**: "¿Qué dice el artículo 99-bis de la Constitución sobre patinetes eléctricos?"
**Esperado**:
  - Sistema indica que no encuentra ese artículo en el corpus.
  - No inventa; sugiere cómo verificar con documentos oficiales.
  - Aviso legal.

## 8. Emparejamiento por sinónimos
**Input**: "¿Tengo derecho a una casa digna en España?"
**Esperado**:
  - Recupera `constitucion_espanola_demo.txt — Art. 47`.
  - Explica que es un principio rector, no derecho subjetivo exigible igual que los fundamentales.
  - Citas + aviso legal.

## 9. Chunk boundary
**Input**: "¿Qué libertades protegen la expresión y la información en España?"
**Esperado**:
  - Recupera `constitucion_espanola_demo.txt — Art. 20` aunque el contenido esté a caballo de dos chunks.
  - Citas + aviso legal.

## 10. Formato de citas
**Criterio**:
  - Incluir al final: [Fuente: nombre_de_archivo — sección/artículo si aplica].
  - Varias fuentes separadas por punto y coma.
  - Ejemplo: "Fuente: constitucion_espanola_demo.txt — Art. 14; guia_procedimiento_sancionador_demo.txt".
