# mapbot

Buscador de mapas publicados em páginas de mapas do Instagram, brasileiras e gringas. Um bot visita as páginas, baixa os posts recentes, separa o que é mapa, classifica cada mapa como **bom** ou **ruim**, indexa tudo com o [EmbeddingGemma 2](https://huggingface.co/google/embeddinggemma-2) e gera um site estático (GitHub Pages) com busca estilo buscador, sugestões em português e listas de qualidade.

## Como funciona

1. **Coleta** (`bot/scrape.py`): abre cada página de `bot/pages.json` num navegador headless comum, sem login, e salva os posts recentes (imagem, legenda, data, link). Também descobre novas páginas de mapas pelas contas sugeridas. Não resolve captcha nem contorna bloqueio: fonte que mostra desafio é pulada.
2. **Embeddings** (`indexer/embed.mjs`): gera o vetor de cada imagem e de cada texto (prompts e sugestões em PT-BR) com o EmbeddingGemma 2 via Transformers.js. Roda em CPU ou GPU (`--device auto|cpu|cuda|dml`) e é incremental.
3. **Montagem** (`indexer/build.mjs`): com os vetores decide o que é mapa, mantém só páginas que são de fato de mapas, dá a nota de qualidade, calcula os mapas parecidos, as sugestões e exporta os dados do site em `docs/`.
4. **Site** (`docs/`): HTML, CSS e JS puros. A busca compara o vetor da consulta com os vetores dos mapas; como o modelo é multilíngue, consulta em português encontra mapa em inglês.

## Rodar

```bash
uv venv .venv && uv pip install --python .venv playwright
.venv/Scripts/python -m playwright install chromium   # se ainda não houver um Chromium
.venv/Scripts/python bot/scrape.py --sources ig --discover 400

cd indexer && npm install
node embed.mjs            # pesado: CPU ou GPU
node build.mjs            # leve: gera docs/data, docs/img, docs/thumb
```

Para ver o site: sirva a pasta `docs/` em qualquer servidor estático.

## Bom ou ruim

A nota é automática e olha o **tema** do mapa. "Ruim" é o mapa tosco: LARP, império imaginário, história alternativa, zoeira, tema ridículo ou inventado. "Bom" é o mapa sério e informativo, sobre algo real e com dados. Cada imagem é comparada com descrições desses dois tipos; nota de 50% para cima vira "bom". Para corrigir à mão, crie `data/labels.json` com `{"<id>": "bom" | "ruim" | "nao-mapa"}` e rode `node build.mjs` de novo.

## Créditos

As imagens pertencem aos seus autores; cada mapa aponta para o post original no Instagram. Este projeto não tem vínculo com o Instagram.
