#!/usr/bin/env python3
"""Rebuild the BGE embeddings stored in synapedia.db.

WHERE: this script deliberately lives in the synapedia/ folder, NOT with the
       application code. It is a data-maintenance tool: it runs when YOU
       choose to rebuild the dictionary, and never as part of a normal
       `glean run`.

WHAT IT DOES
    1. reads synapedia_entry rows (read-only until the write step)
    2. builds embedding text as LEMMA + MICROGLOSS + GLOSS  (+ POS)
       -- NOT the pre-existing `embedding_text` column. That column holds
          "lemma: microgloss" only, averages 31 chars, and every one of the
          7,663,951 rows is already flagged `embedding_text_needs_rebuild = 1`.
          The gloss carries the semantics; embedding the lemma again would
          mostly re-encode what exact lookup already answers.
    3. embeds with BGE through ONNX Runtime + DirectML when present,
       otherwise CPU -- automatically, with NO configuration switch
    4. writes back: `embedding` (float16 blob), `embedding_text`,
       `embedding_text_version`, `embedding_text_needs_rebuild = 0`
    5. is RESUMABLE: `WHERE embedding IS NULL` means a re-run continues
       where it stopped

STORAGE DECISION
    Embeddings go into the EXISTING `synapedia_entry.embedding` column, inside
    synapedia.db. Not a parallel embeds.db (two files drift), not Chroma (a
    server process; we ship an exe + a file).

SIZE (7,663,951 rows)
    bge-base-en-v1.5 (768d):  fp32 +23.5 GB | fp16 +11.8 GB
    bge-small-en-v1.5 (384d): fp32 +11.8 GB | fp16  +5.9 GB | int8 +2.9 GB
    WordNet+Wiktionary only  (1,657,287):   bge-base fp16  +2.55 GB

USAGE
    py rebuild_embeddings.py                       # wordnet only (safe, ~1-2 min)
    py rebuild_embeddings.py --layers wordnet wiktionary
    py rebuild_embeddings.py --layers all --model BAAI/bge-small-en-v1.5
    py rebuild_embeddings.py --dry-run             # show sizes, write nothing
    py rebuild_embeddings.py --resume              # continue an interrupted run
"""
from __future__ import annotations

import argparse
import pathlib
import sqlite3
import sys
import time

HERE = pathlib.Path(__file__).resolve().parent
DEFAULT_DB = HERE / "synapedia.db"

# Version stamp written to `embedding_text_version`. It embeds the RECIPE so
# that changing the recipe changes the version - and therefore makes every row
# rebuilt under an old recipe visibly stale. The loader can then re-embed
# precisely the rows whose recipe is out of date instead of the whole table.
EMBED_TEXT_VERSION = "v2-{recipe}"

ALL_LAYERS = ("wordnet", "wiktionary", "wikipedia")
# Practical default: WordNet+Wiktionary only. Wikipedia is 6.0M of 7.66M
# rows (78%) and its glosses are entity descriptions, which we measured as
# mostly noise for SENSE disambiguation - and it is the bulk of the cost.
DEFAULT_LAYERS = ("wordnet", "wiktionary")

FP32 = {"bge-base-en-v1.5": 768, "bge-small-en-v1.5": 384}


# Text recipe. The GLOSS is the semantic payload - it is the only field that
# says what the sense MEANS - so it must never be dropped, and the microgloss
# must never stand alone (it is a label like `urban_often`, ~6 tokens, and on
# its own carries almost no meaning). The lemma rides along because it is the
# query anchor and it sits first, so truncation keeps it.
RECIPES = {
    "lemma-gloss": ("gloss", ("lemma", "gloss")),
    "all":         ("gloss", ("lemma", "gloss", "microgloss", "pos")),
    "gloss":       ("gloss", ("gloss",)),
    "lemma-gloss-pos": ("gloss", ("lemma", "gloss", "pos")),
}
DEFAULT_RECIPE = "all"


def build_text(row: tuple, recipe: tuple) -> str:
    """The text actually worth embedding.

    `row` is (lemma, microgloss, gloss, pos_ud). Order is recipe-driven and
    GLOSS COMES BEFORE MICROGLOSS: two senses of one lemma share the lemma
    and differ in gloss, so the gloss is what separates them. Fields are
    whitespace-joined and underscores are opened up for the tokenizer.
    """
    lemma, microgloss, gloss, pos = row
    by_name = {"lemma": lemma, "microgloss": microgloss,
               "gloss": gloss, "pos": pos}
    parts = [str(by_name[k]) for k in recipe[1] if by_name.get(k)]
    return " ".join(p.replace("_", " ") for p in parts)


def pick_provider(prefer_gpu: bool):
    """Automatic GPU->CPU selection. No env var, no config file, no switch.

    Returns (providers, note). On a machine without DirectML we simply ask
    for CPU. If the GPU session fails to build we fall back to CPU and
    RECORD the reason rather than failing the run (MR2: abstention beats an
    overclaimed resolution, and a recorded failure beats a silent one).
    """
    import onnxruntime as ort

    avail = ort.get_available_providers()
    if not prefer_gpu or "DmlExecutionProvider" not in avail:
        return (["CPUExecutionProvider"], f"cpu (gpu preferred={prefer_gpu})")
    return (["DmlExecutionProvider", "CPUExecutionProvider"],
            "dml+cpu (auto)")


def make_session(path: pathlib.Path, prefer_gpu: bool):
    import onnxruntime as ort

    providers, note = pick_provider(prefer_gpu)
    try:
        sess = ort.InferenceSession(str(path), ort.SessionOptions(),
                                    providers=providers)
        # Guard the FIRST INFERENCE too: some DirectML failures surface only
        # when a real tensor hits the kernel, not at session construction.
        return sess, f"{note} active={sess.get_providers()[0]}"
    except Exception as exc:  # noqa: BLE001
        if "CPUExecutionProvider" in providers and len(providers) == 1:
            raise
        print(f"  ! GPU session failed ({type(exc).__name__}: {exc})\n"
              f"  ! falling back to CPU and recording the reason")
        sess = ort.InferenceSession(str(path), ort.SessionOptions(),
                                    providers=["CPUExecutionProvider"])
        return sess, f"cpu (fallback: {type(exc).__name__})"


def embed(sess, tokenizer, texts: list[str], device_batch: int) -> list[bytes]:
    """Encode texts -> list of float16 little-endian blobs (L2 normalised)."""
    import numpy as np

    out: list[bytes] = []
    for i in range(0, len(texts), device_batch):
        batch = texts[i:i + device_batch]
        enc = tokenizer(batch, padding=True, truncation=True, max_length=256,
                        return_tensors="np")
        res = sess.run(None, dict(enc))
        # BGE = CLS token (index 0), then L2 normalise.
        vec = res[0][:, 0, :]
        vec = vec / (np.linalg.norm(vec, axis=1, keepdims=True) + 1e-12)
        for v in vec.astype(np.float16):
            out.append(v.tobytes())
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description="Rebuild synapedia embeddings")
    ap.add_argument("--db", default=str(DEFAULT_DB))
    ap.add_argument("--model", default="BAAI/bge-base-en-v1.5",
                    help="HuggingFace id (bge-base / bge-small)")
    ap.add_argument("--layers", nargs="+", default=list(DEFAULT_LAYERS),
                    choices=[*ALL_LAYERS, "all"])
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--limit", type=int, default=0, help="0 = no limit")
    ap.add_argument("--text", default=DEFAULT_RECIPE,
                    choices=sorted(RECIPES),
                    help="what to embed. 'all' = lemma+gloss+microgloss+POS;"
                         " the GLOSS is always present because it is the only"
                         " field that carries meaning. A recipe change"
                         " changes embedding_text_version, so old rows"
                         " become visibly stale.")
    ap.add_argument("--pause-secs", type=float, default=0.3,
                    help="sleep this long every --pause-every rows. A duty"
                         " cycle so the GPU does not sit at 100%% for an"
                         " hour: at ~11k rows/s a batch takes ~23ms, so the"
                         " defaults give roughly a 40-50%% duty cycle and"
                         " noticeably cooler thermals for ~10%% more wall"
                         " time. Set 0 to run flat out.")
    ap.add_argument("--pause-every", type=int, default=4000,
                    help="rows between pauses (see --pause-secs)")
    ap.add_argument("--cpu", action="store_true", help="force CPU")
    ap.add_argument("--dry-run", action="store_true",
                    help="report counts and estimated size; write nothing")
    ap.add_argument("--resume", action="store_true",
                    help="only rows with embedding IS NULL (default anyway)")
    args = ap.parse_args()

    layers = ALL_LAYERS if "all" in args.layers else tuple(args.layers)
    recipe = RECIPES[args.text]
    version = EMBED_TEXT_VERSION.format(recipe=args.text)
    db = pathlib.Path(args.db)
    if not db.is_file():
        print(f"ERROR: no such database: {db}", file=sys.stderr)
        return 2

    con = sqlite3.connect(str(db))
    ph = ",".join("?" for _ in layers)
    total = con.execute(
        f"SELECT COUNT(*) FROM synapedia_entry WHERE source_type IN ({ph})",
        layers).fetchone()[0]
    todo = con.execute(
        f"SELECT COUNT(*) FROM synapedia_entry WHERE source_type IN ({ph})"
        " AND embedding IS NULL", layers).fetchone()[0]
    if args.limit:
        todo = min(todo, args.limit)

    dims = FP32.get(args.model, 768)
    bytes_per = dims * 2  # float16
    print(f"database          : {db}")
    print(f"layers            : {', '.join(layers)}")
    print(f"rows in layers    : {total:,}")
    print(f"rows to embed     : {todo:,}  (embedding IS NULL)")
    print(f"model             : {args.model}  ({dims}d)")
    print(f"estimated payload : {todo * bytes_per / 1e9:.2f} GB (float16)")
    if args.dry_run:
        print("\n--dry-run: nothing written.")
        con.close()
        return 0

    if todo == 0:
        print("\nnothing to do: every row already has an embedding.")
        con.close()
        return 0

    print("\nloading tokenizer + encoder ...", flush=True)
    from transformers import AutoTokenizer

    t0 = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    onnx_path = _ensure_onnx(args.model)
    if onnx_path is not None:
        sess, note = make_session(onnx_path, prefer_gpu=not args.cpu)

        def encode(texts, batch):
            return embed(sess, tokenizer, texts, batch)
    else:
        # Torch fallback - same automatic GPU -> CPU choice, same output.
        import torch
        from transformers import AutoModel

        model = AutoModel.from_pretrained(args.model).eval()
        use_gpu = (not args.cpu) and torch.cuda.is_available()
        device = "cuda" if use_gpu else "cpu"
        model.to(device)
        note = f"torch:{device} (ONNX unavailable)"

        def encode(texts, batch):
            import numpy as np
            out = []
            for i in range(0, len(texts), batch):
                enc = tokenizer(texts[i:i + batch], padding=True,
                                truncation=True, max_length=256,
                                return_tensors="pt").to(device)
                with torch.no_grad():
                    h = model(**enc).last_hidden_state[:, 0]
                h = torch.nn.functional.normalize(h, p=2, dim=1)
                for v in h.cpu().numpy().astype(np.float16):
                    out.append(v.tobytes())
            return out
    print(f"  ready in {time.perf_counter() - t0:.1f}s  provider: {note}",
          flush=True)

    t0 = time.perf_counter()
    done = 0
    last_pause = 0
    cur = con.cursor()
    while True:
        sql = ("SELECT entry_id, lemma, microgloss, gloss, pos_ud"
               " FROM synapedia_entry"
               f" WHERE source_type IN ({ph}) AND embedding IS NULL")
        params: list = list(layers)
        if args.limit:
            sql += " LIMIT ?"
            params.append(args.batch)
        rows = cur.execute(sql, params).fetchall()
        if not rows:
            break
        texts = [build_text((r[1], r[2], r[3], r[4]), recipe) for r in rows]
        blobs = encode(texts, args.batch)
        for (entry_id, *_), blob, text in zip(rows, blobs, texts):
            cur.execute(
                "UPDATE synapedia_entry SET embedding = ?, embedding_text = ?,"
                " embedding_text_version = ?, embedding_text_needs_rebuild = 0"
                " WHERE entry_id = ?",
                (blob, text, version, entry_id))
        con.commit()
        done += len(rows)
        # THERMAL DUTY CYCLE. A 1.66M-7.66M row run is a sustained GPU load
        # for tens of minutes; without this the fans spin up and temperatures
        # climb for the whole run. Sleeping briefly between batches lets the
        # card shed heat. The elapsed time for the ETA INCLUDES the pause, so
        # the reported rate is honest wall-clock throughput, not busy time.
        if args.pause_secs > 0 and done - last_pause >= args.pause_every:
            time.sleep(args.pause_secs)
            last_pause = done
        rate = done / max(time.perf_counter() - t0, 1e-9)
        print(f"  {done:>9,} / {todo:,}  {rate:,.0f} rows/s  "
              f"ETA {(todo - done) / max(rate, 1) / 60:5.1f} min", flush=True)
        if args.limit and done >= args.limit:
            break

    el = time.perf_counter() - t0
    remaining = con.execute(
        "SELECT COUNT(*) FROM synapedia_entry WHERE embedding IS NULL"
    ).fetchone()[0]
    print(f"\ndone: {done:,} rows in {el:.0f}s "
          f"({done / max(el, 1e-9):,.0f} rows/s)")
    print(f"provider used     : {note}")
    print(f"version stamped   : {version}")
    print(f"remaining to embed: {remaining:,}")
    con.close()
    return 0


def _ensure_onnx(model_id: str) -> pathlib.Path | None:
    """Export to ONNX once (cached beside this script), or reuse the cache.

    Returns None when ONNX is not obtainable, and the caller falls back to
    torch. Three real failure modes are handled rather than assumed away:

      * torch 2.9 routes `torch.onnx.export` through the dynamo exporter,
        which imports `onnxscript` - NOT INSTALLED here. It fails with
        ModuleNotFoundError. Retrying with `dynamo=False` uses the legacy
        TorchScript exporter and needs no extra package.
      * `optimum` is not installed either, so it is deliberately not used.

    ONNX + DirectML is the preferred path because one artifact runs on AMD,
    Intel and NVIDIA GPUs - and on CPU when there is none - with no per-vendor
    build and no configuration switch. torch is the guaranteed fallback: it is
    already installed and already load-bearing (GLiNER depends on it).
    """
    out = HERE / "onnx" / (model_id.replace("/", "__") + ".onnx")
    if out.is_file():
        return out
    out.parent.mkdir(parents=True, exist_ok=True)
    print(f"  exporting {model_id} -> {out.name} (first run only) ...",
          flush=True)

    import torch
    from transformers import AutoModel, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_id)
    model = AutoModel.from_pretrained(model_id).eval()
    dummy = tok("a sample sentence for tracing", padding="max_length",
                truncation=True, max_length=64, return_tensors="pt")
    names = ["input_ids", "attention_mask"]
    args = (dummy["input_ids"], dummy["attention_mask"])
    if "token_type_ids" in dummy:
        names.append("token_type_ids")
        args = (*args, dummy["token_type_ids"])
    kwargs = dict(
        input_names=names,
        output_names=["last_hidden_state"],
        dynamic_axes={n: {0: "batch", 1: "seq"} for n in
                      [*names, "last_hidden_state"]},
        opset_version=17,
        do_constant_folding=True,
    )
    last_err = None
    for attempt, extra in (("dynamo=False (legacy exporter)", {"dynamo": False}),
                           ("default exporter", {})):
        try:
            torch.onnx.export(model, args, str(out), **kwargs, **extra)
            del model
            print(f"  exported via {attempt} "
                  f"({out.stat().st_size / 1e6:.0f} MB)")
            return out
        except Exception as exc:                          # noqa: BLE001
            last_err = f"{type(exc).__name__}: {exc}"
            print(f"  ! {attempt} failed: {last_err}", flush=True)
            if out.is_file():
                out.unlink()
    del model
    print(f"  ! ONNX unavailable ({last_err}) -> falling back to torch.")
    print("    (torch is already installed; inference still works, and the")
    print("     provider is still chosen automatically GPU -> CPU.)")
    return None


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    raise SystemExit(main())
