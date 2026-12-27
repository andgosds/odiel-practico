# Odiel · Taller de segmentación de fisuras

**[Descargar el taller completo en ZIP (277 MB)](https://github.com/andgosds/odiel-practico/releases/download/v1.0.0/Odiel-practico.zip)** · Incluye los dos cuadernos ejecutados, las versiones de lectura, las imágenes, las 99 anotaciones y los pesos. Inicia sesión en GitHub con la cuenta invitada para descargarlo.

![Evolución del Dice y del error de longitud en los 23 recortes de prueba](resultados/mejora.png)

Descomprime el ZIP completo y conserva las carpetas junto a los dos cuadernos. Para **ver las gráficas sin ejecutar código**, abre en tu navegador [el proyecto completo](01-proyecto-completo-odiel.html) o [el taller de anotación](02-anotacion-asistida-por-ia.html). Las imágenes están integradas en cada HTML. Pulsa «Ver código» para desplegar las instrucciones de cada paso.

Para experimentar con los datos, utiliza los cuadernos de Jupyter:

1. [De la ortofoto al presupuesto](01-proyecto-completo-odiel.ipynb). Sigue la evolución de una misma fisura y compara el coste de tres escenarios.
2. [Anotación asistida por IA](02-anotacion-asistida-por-ia.ipynb). Convierte trazos en máscaras, contrasta borradores con etiquetas revisadas y genera las tres particiones.

## Ejecución

En un entorno Python 3.12 o posterior, desde esta carpeta:

```bash
python -m pip install -r requirements.txt
python -m jupyterlab
```

En JupyterLab abre el cuaderno y selecciona **Ejecutar → Ejecutar todas las celdas**. El modo guiado funciona en CPU, sin PyTorch ni servicios de IA externos. Las salidas se regeneran en `practica/`. Copia a otro directorio las que quieras conservar antes de repetir una práctica.

**Opcional:** instala [PyTorch](https://pytorch.org/get-started/locally/) 2.6 o posterior de la serie 2, según tu equipo. El cuaderno 01 permite:

- `ENTRENAR`: repite el ajuste desde los pesos iniciales, una semilla y 40 épocas. `n_train` selecciona 12 (por defecto), 24, 34 o 54 ejemplos. Puedes comenzar con una época. Se guarda el mejor estado en `practica/ajuste_<semilla>.pt`. Se actualizan todos los parámetros con las estadísticas de BatchNorm fijas. El ajuste de práctica queda separado del trío histórico.
- `REPETIR_PRUEBA`: vuelve a calcular las probabilidades en validación y prueba con los tres pesos finales. `REPETIR_RUTA`: ejecuta esos pesos sobre las siete tiras. Para cambiar el umbral de las tiras es necesario repetir la ruta. En CPU puede tardar mucho.

## Material incluido

- `datos/`: fragmento de ortofoto, tiras rectificadas, geometría, anotaciones, zonas válidas, referencias binarias y selección de candidatas. La rectificación de ejemplo utiliza un fragmento real de la hoja 0-0 y su eje guardado. Las siete tiras se entregan ya extraídas. T03 queda excluido.
- `resultados/`: máscaras recalculadas de los ensayos, probabilidades iniciales y finales, curvas, tablas y máscaras de ruta. El taller usa las versiones de 12, 24, 34 y 54 ejemplos de entrenamiento de la prueba fija. Las propuestas del 02 se obtuvieron aplicando seis redes ajustadas con 34 ejemplos a los 20 recortes activos. El mapa de A-01 conserva el encuadre anterior a su revisión.
- `pesos/`: estado inicial de U-Net++ y ajustes locales con semillas 42, 43 y 44. Las otras etapas se estudian con las máscaras y métricas incluidas.
- `src/`: preparación del dataset, geometría, red, evaluación y figuras. `verificacion.json` documenta las comprobaciones de entrega.

**Alcance.** Las referencias visuales son provisionales. Las métricas se calculan sobre 23 recortes de prueba históricos, consultados en varias comparaciones. Las detecciones en las tiras completas están restringidas al firme, sin aplicar las exclusiones manuales de los recortes ni un filtro de longitud mínima. Los metros son candidatos a inspección. Se requiere comprobación técnica en campo. Los consumos y los precios se usan solo como ejemplo.

**Procedencia y uso.** Ortofotos y anotaciones del Odiel para uso interno del curso. No redistribuir sin revisar los derechos. Pesos de partida de *Multi-Source Pavement Crack Segmentation v1.0.0*, Chaudhry Abu Bakar Imran y Flavia-Ioana Patrascu, [Zenodo](https://doi.org/10.5281/zenodo.22697998), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Se extrajo el estado de la red y se incluyen tres adaptaciones al Odiel.
