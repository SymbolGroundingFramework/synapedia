# Attribution and source licences

This repository contains **build scripts, not data**. Running them downloads
public datasets and produces a local `synapedia.db`. This file records what
those datasets are, the terms they carry, and what those terms ask of you.

It is a good-faith summary, not legal advice. Where a term is summarised below,
the upstream licence governs — links are given so you can read the original.

---

## 1. Open English WordNet (OEWN)

| | |
|---|---|
| Used for | WordNet senses, synsets, hypernym structure |
| Licence | **CC BY 4.0** |
| Published by | Global WordNet Association |
| Home | https://en-word.net/ |
| Release | [2025-edition](https://github.com/globalwordnet/english-wordnet/releases/tag/2025-edition) |
| File | `english-wordnet-2025.xml.gz` |
| Obligation | Attribute Open English WordNet and the Global WordNet Association |

OEWN is itself derived from Princeton WordNet; see `WNDB_License.txt` in the
OEWN repository for the underlying terms.

## 2. Wiktionary (English), via Wiktextract / kaikki.org

| | |
|---|---|
| Used for | Wiktionary senses, parts of speech, glosses |
| Licence | **CC BY-SA 3.0** |
| Published by | Wiktextract project / Tatu Ylonen (kaikki.org) |
| Home | https://kaikki.org/dictionary/ |
| File | `raw-wiktextract-data.jsonl` |
| Obligation | **Attribute, and share alike** |

## 3. Wikipedia (English) article summaries, via DBpedia

| | |
|---|---|
| Used for | Encyclopedic entries (~6M) |
| Licence | **CC BY-SA** — Wikipedia text is CC BY-SA; DBpedia republishes it under the same family |
| Source | DBpedia short abstracts, 2021.12.01 release |
| Download | `https://downloads.dbpedia.org/repo/dbpedia/text/short-abstracts/2021.12.01/short-abstracts_lang=en.ttl.bz2` |
| Obligation | **Attribute, and share alike** |

## 4. BAAI/bge-base-en-v1.5 — embedding model

| | |
|---|---|
| Used for | Vectors in `rebuild_embeddings.py` |
| Licence | **MIT** |
| Home | https://huggingface.co/BAAI/bge-base-en-v1.5 |
| Note | Downloaded, never committed — see `.gitignore` |

---

## What this means for a built `synapedia.db`

`synapedia.db` is a **derivative** of sources 1–3. That does not restrict what
you may do with it — you can use it, modify it, and build products on it — but
two obligations travel with it:

1. **Attribution.** Keep this file, or an equivalent notice naming the three
   sources, with any copy you distribute.
2. **Share-alike.** The Wikipedia and Wiktionary portions remain CC BY-SA. If
   you redistribute a *modified* database, those portions must stay under the
   same terms. The OEWN portion is CC BY (attribution only, no share-alike).

Because sources 1–3 are combined into one artifact, the practical rule is:
**treat any redistributed `synapedia.db` as CC BY-SA**, and state which
upstream releases it was built from.

## This repository's own code

The scripts are original work and are licensed **MIT** — see [LICENSE](LICENSE).
The licences above attach to the data the scripts process, not to the scripts.

---

## How these were checked

Verified against primary sources on **2026-11-10**:

- `en-word.net` states OEWN is "released under the Creative Commons Attribution
  (CC-BY) 4.0 License".
- kaikki.org / Wiktextract publish under CC BY-SA 3.0.
- DBpedia publishes Wikipedia-derived text under CC BY-SA.

If an upstream changes its terms, this file becomes wrong. Fix it rather than
letting it drift.
