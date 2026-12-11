<div align="center">

# 🧬 model-genealogy

### El árbol genealógico de los modelos de IA, leído directamente de sus pesos

**[🌳 Explora el árbol interactivo](https://alejandrorodriguezalvarez884-dot.github.io/model-genealogy/)**

[![Ver la página](https://img.shields.io/badge/demo-en%20vivo-2ea44f?style=for-the-badge)](https://alejandrorodriguezalvarez884-dot.github.io/model-genealogy/)
[![Detalle técnico](https://img.shields.io/badge/detalle-t%C3%A9cnico-257de0?style=for-the-badge)](docs/TECNICO.md)

<a href="https://alejandrorodriguezalvarez884-dot.github.io/model-genealogy/">
  <img src="docs/img/showcase.png" alt="Árbol radial de la familia Mistral-7B: el modelo original en el centro y sus derivados alrededor" width="820">
</a>

</div>

## 🤔 ¿Qué es esto?

En Hugging Face hay cientos de miles de modelos, y casi todos descienden de unos pocos: alguien
coge un modelo, lo reentrena, lo comprime o lo mezcla con otro, y lo vuelve a publicar.

Quién viene de quién solo consta en la ficha que escribe cada autor, y esa ficha a veces está
incompleta o directamente equivocada.

**model-genealogy no lee la ficha.** Mira dentro del modelo, compara sus números con los de otros
y deduce el parentesco, igual que una prueba de ADN.

## 👪 Los tres parentescos que reconoce

```mermaid
flowchart LR
    B(["⚪ Modelo original"])
    F(["🔵 Fine-tune<br/>el original, reentrenado"])
    Q(["🟩 Cuantización<br/>el mismo modelo, comprimido"])
    O(["🔵 Otro fine-tune"])
    M(["🔶 Merge<br/>mezcla de varios padres"])
    B --> F
    B --> O
    F --> Q
    F --> M
    O --> M
```

| | Parentesco | Qué significa |
|:-:|---|---|
| 🔵 | **Fine-tune** | Un modelo reentrenado para hacer algo mejor. Tiene un padre. |
| 🔶 | **Merge** | Una mezcla de dos o tres modelos. Tiene varios padres, y se estima cuánto aporta cada uno. |
| 🟩 | **Cuantización** | El mismo modelo, comprimido para que ocupe menos. |

## 📊 En números

<div align="center">

| 🎯 31 de 33 | 🔶 10 de 10 | 🪶 0,23 % |
|:-:|:-:|:-:|
| **padres acertados**<br/>en la familia Mistral-7B | **mezclas detectadas**<br/>sin ninguna falsa | **de cada modelo leído**<br/>cabe en un portátil |

</div>

- **Acierta más que la propia ficha.** En la familia Mistral, la etiqueta de la ficha solo señala
  al padre correcto en 22 de 33 casos.
- **Casi no descarga nada.** De 453 GB de modelos lee 1 GB: unas pocas muestras de cada fichero
  bastan como huella.
- **Encuentra fichas que no cuadran.** Los dos «fallos» de Mistral son modelos cuyos pesos
  contradicen lo que declara su autor. En el árbol salen marcados en rojo con «≠ card».

### ⚖️ Y con una familia que no había visto

El método se afinó con Mistral, así que esos números son optimistas. Al probarlo con otra familia
(Qwen2.5-0.5B, 20 modelos):

| | Padres acertados |
|---|:-:|
| Primer intento, sin tocar nada | 7 de 17 |
| Tras corregir los fallos que aparecieron | **13 de 17** |
| La ficha del autor | 16 de 17 |

Aquí gana la ficha: es una familia bien documentada. Y el 13 ya no es una prueba limpia, porque
los arreglos se hicieron viendo estos fallos. Hace falta una tercera familia para medirlo de verdad.

## 🌳 Cómo leer el árbol

- **El centro** es el modelo original de la familia.
- **Cuanto más lejos del centro**, más han cambiado los pesos respecto al original.
- **Línea continua**: de quién desciende. **Arco discontinuo**: los otros padres de una mezcla.
- **Aro rojo**: lo deducido de los pesos no coincide con lo que dice la ficha.

En la [página interactiva](https://alejandrorodriguezalvarez884-dot.github.io/model-genealogy/)
puedes pasar el cursor por cualquier modelo para ver su ascendencia, y hacer clic en una mezcla
para ver cuánto tomó de cada padre, capa a capa.

## 🚧 Lo que todavía no hace

- **No sabe quién fue primero solo con los pesos.** El parecido es simétrico, así que para elegir
  al «abuelo» de cada familia usa la fecha de publicación.
- **Se le escapan algunas mezclas** cuando el resultado queda casi idéntico a uno de los padres.
- **Solo se ha probado con dos familias pequeñas.** El objetivo es el árbol de todo el Hub; esto es
  el primer paso.

## 🚀 Pruébalo

```bash
uv sync
uv run model-genealogy showcase data/ground_truth.yaml data/heldout_qwen.yaml --out out/index.html
```

La primera vez lee las muestras de cada modelo desde Hugging Face y las guarda; después no vuelve
a tocar la red.

## 📚 Para saber más

- **[Detalle técnico](docs/TECNICO.md)**: cómo se calcula la huella, cómo se reconstruye el árbol,
  resultados completos y limitaciones.
- **Informes por familia**: [Mistral](out/mistral/report.md) · [Qwen](out/qwen/report.md) ·
  [sintética](out/synthetic/report.md)
