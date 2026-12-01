# Synapedia

**A public dictionary: seven million senses, each with an address.**

Part of the [Symbol Grounding Framework](https://github.com/SymbolGroundingFramework). Synapedia supplies the **addresses** that claims point at — which sense of *bank* a claim means — so that two systems can join on meaning rather than on a string.

Synapedia is bootstrapped from three open lexical sources — Open English WordNet, English Wiktionary, and English Wikipedia article summaries — into a single SQLite dictionary where every entry is a *sense*, not a word, and carries a canonical address:

```
en.bank.financial_institution.noun
en.bank.water_edge.noun
en.bank.save_money.verb
```

The address is the point. A store keyed on the bare lemma `bank` routes every fact about every sense of the word to one node, and no downstream disambiguation can repair that, because every access path still goes through the overloaded key.

## This repository holds the scripts, not the data

The built dictionary is roughly **69 GB** across the downloaded corpora and the SQLite artifact. None of it is here, and none of it should be. Every byte is either downloadable from a documented URL or regenerable by running these scripts.

| Not included | Size | Get it |
|---|---|---|
| `wikipedia/wikipedia_abstracts.ttl`, `abstracts.json` | 2.5 GB, 2.1 GB | `wikipedia/wikipedia_howto.txt` |
| `wiktionary/raw-wiktextract-data.jsonl` | 22 GB | `wiktionary/get_wikktionary.txt` |
| `wordnet/english-wordnet-2025.xml` | 85 MB | `wordnet/wordnet_howto.txt` |
| `onnx/BAAI__bge-base-en-v1.5.onnx` | 418 MB | [huggingface.co/BAAI/bge-base-en-v1.5](https://huggingface.co/BAAI/bge-base-en-v1.5) |
| `synapedia.db` | ~29 GB | the result of the build below |

## Build order

```
1. wordnet/load_wordnet.py                    → wordnet.db
2. wikipedia/extract_abstracts.py             → abstracts.json
   wikipedia/load_wikipedia.py                → wikipedia.db
3. wiktionary/load_wiktionary_to_db.py        → wiktionary_raw.db
4. create_empty_db.py                         → empty synapedia.db (schema)
5. load_synapedia_from_wordnet_db.py          ┐
   load_synapedia_from_wikipedia.py           ├→ populate synapedia.db
   load_synapedia_from_wiktionary.py          ┘
6. create_microgloss.py                       → disambiguating microgloss per sense
7. build_fragment_index.py                    → lookup index tables
8. rebuild_embeddings.py                      → vectors (needs the ONNX model)
```

Steps 1–3 produce intermediates that step 5 consumes; each loader documents its own flags.

## What each step is for

- **Loaders** put senses in with their part of speech, gloss, synonyms and source attribution.
- **`create_microgloss.py`** generates the terse disambiguator that becomes part of the canonical address. It is the hardest part of the build; its write contract and uniqueness doctrine are documented at the top of the script.
- **`build_fragment_index.py`** creates the five lookup tables that make keyword search fast: lemma fragments, stemmed fragments, aliases with trust tiers, gloss fragments, microgloss fragments.
- **`rebuild_embeddings.py`** attaches vectors. Vectors route candidates; they never decide truth.

## Sources and licensing

Open English WordNet (CC BY 4.0), Wiktionary via Wiktextract (CC BY-SA 3.0), Wikipedia via DBpedia (CC BY-SA), and the BAAI embedding model (MIT).

A built `synapedia.db` is a derivative of those sources: attribute them, and treat the redistributed database as CC BY-SA. Full detail in **[ATTRIBUTION.md](ATTRIBUTION.md)**. The scripts in this repository are MIT — see [LICENSE](LICENSE).

## Status

Phase: bootstrapping. `create_microgloss.py` (v3.1.1) is the shipped generator; the type-lattice and microgloss-harness scripts are not in this repository yet.

*Part of the [Symbol Grounding Framework](https://github.com/SymbolGroundingFramework/sgf).*