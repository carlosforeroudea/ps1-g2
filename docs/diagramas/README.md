# Diagramas de arquitectura

Siete vistas del sistema **tal como quedó construido**, en Mermaid. GitHub y
VS Code los renderizan sin instalar nada: basta abrir el `.mmd`.

Cada diagrama responde a una pregunta distinta. No son siete versiones de la
misma figura.

| # | Diagrama | Responde a |
|---|---|---|
| 1 | [Contexto y despliegue](01-contexto-y-despliegue.mmd) | ¿Qué piezas hay en producción y quién habla con quién? |
| 2 | [Canalización de referencia](02-canalizacion.mmd) | ¿Cómo se relacionan estrategia, modelo e instrumentación? |
| 3 | [Abstracciones centrales](03-abstracciones.mmd) | ¿Cuáles son los tipos y qué protocolo implementa cada uno? |
| 4 | [Estrategias de contexto](04-estrategias-de-contexto.mmd) | ¿Qué hace cada estrategia y cuánto cuesta? |
| 5 | [Ingesta de PDF](05-ingesta-de-pdf.mmd) | ¿Cómo se pasa de un PDF al cuerpo del artículo? |
| 6 | [Flujo experimental](06-flujo-experimental.mmd) | ¿Cómo se llegó de 6.440 artículos a una decisión? |
| 7 | [Integración y despliegue](07-integracion-y-despliegue.mmd) | ¿Qué ocurre al empujar a `main`? |

---

## Las dos ideas que cargan el diseño

**El modelo vive *dentro* de la estrategia** (diagrama 2). No es un paso
posterior. Eso es lo que permite que map-reduce lo invoque N veces sin que
nada más en el sistema se entere.

**La instrumentación rodea la estrategia completa**, no cada invocación. Si
rodeara el modelo, map-reduce reportaría el costo de 1 de N invocaciones y la
comparación entre celdas del factorial sería inválida. El hallazgo principal
del proyecto —que map-reduce no compra calidad— solo es medible porque la
instrumentación está donde está.

---

## Estado de lo dibujado

Casi todo lo representado está desplegado. Dos excepciones, marcadas aquí para
que el diagrama no prometa de más:

| Elemento | Estado |
|---|---|
| Limitador de uso (diagrama 1) | Implementado y probado, **sin desplegar** |
| Caché de capas entre construcciones (diagrama 7) | **Pendiente**: el orden del `Dockerfile` ya lo permite, pero falta `cloudbuild.yaml` con `--cache-from` |
| Todo lo demás | En producción |

---

## Renderizar a SVG o PDF

Para el artículo o las diapositivas:

```bash
npx -y @mermaid-js/mermaid-cli -i 01-contexto-y-despliegue.mmd -o 01.svg
```

Para todos de una vez:

```bash
for f in *.mmd; do npx -y @mermaid-js/mermaid-cli -i "$f" -o "${f%.mmd}.svg"; done
```

Alternativa sin instalar nada: pegar el contenido en
[mermaid.live](https://mermaid.live) y exportar desde allí.

Para incluirlos en el artículo LaTeX, exportar a PDF (`-o nombre.pdf`) y
añadir en el preámbulo `\usepackage{graphicx}`:

```latex
\begin{figure}[t]
  \centering
  \includegraphics[width=\columnwidth]{figuras/02-canalizacion.pdf}
  \caption{Canalización de referencia. El modelo se invoca desde dentro de la
  estrategia, y la instrumentación envuelve la estrategia completa.}
  \label{fig:canalizacion}
\end{figure}
```

---

## Historia

[escenarios-evaluados.md](escenarios-evaluados.md) conserva los tres
escenarios de despliegue que se evaluaron en Fase 2 y por qué se eligió el
híbrido de entonces. **Sus conclusiones fueron superadas** por los resultados
del factorial: la cola asíncrona se descartó y el despliegue acabó en Cloud
Run, no en HF Spaces.

`escenarios-arquitectura.drawio` es el diagrama de aquella fase. Se mantiene
por trazabilidad; **no describe el sistema actual**.
