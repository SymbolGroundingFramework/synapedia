#!/usr/bin/env python3
"""
create_microgloss.py — Synapedia microgloss generator, SELF-CONTAINED (v3.1.1).

100% self-contained: the frequency index and the full generation algorithm
(formerly _archive/freq_index.py + _archive/gloss_gen.py) are folded into
this one file.  No imports from _archive (the folder was removed 2026-09-08;
the hill-climb harness lives in harness/ and ships its own copies of the
old modules; the pre-change code is preserved in _backup_pre_perf_20260908).

WHAT THIS SCRIPT WRITES (the "write contract")
----------------------------------------------
One final UPDATE per entry, after ALL three sources are generated and
collision-resolved:

    UPDATE synapedia_entry
    SET microgloss       = <the microgloss>,
        canonical_id     = en.<lemma>.<microgloss>.<pos_ud>.<namespace>,
        embedding_text   = "<lemma>: <microgloss>",
        is_microgloss_provisional = 0,
        microgloss_source = 'gloss_gen_v3'
        embedding_text_needs_rebuild = 0          -- (v3.1.1: was left stale=1)
    WHERE entry_id = ?

  * canonical_id format (owner spec 2026-09-08): ISO-lang.lemma.microgloss.
    part-of-speech.namespace — namespace is the PLAIN source name
    (wordnet | wiktionary | wikipedia; NO container prefix).  Segments are
    sanitized (lowercase, non-alnum -> '_', collapsed).
  * embedding_text is the retrieval payload ("lemma: microgloss").  The
    `embedding` BLOB column is intentionally NEVER written — the workspace
    decision is NO vector embeddings (deterministic artifact, no model
    lock-in); lexical retrieval on embedding_text measured MRR 0.942 vs
    0.051 random baseline (harness/_tierc_retrieval_probe.py).
  * is_preferred: a TARGETED second UPDATE touches ONLY spelling-variant
    group members (centre/center share a microgloss; the US/ASCII form
    gets is_preferred=1 — owner doctrine: US-focused consistent choice).
  * Nothing else in the DB is ever written.  Temp state lives in
    .tmp_mg.db + .tmp_mg_checkpoint.json (safe to delete any time).

UNIQUENESS DOCTRINE (owner 2026-09-08)
--------------------------------------
A microgloss must be unique ONLY within its (lemma-group, source) — the
canonical_id's namespace segment makes cross-source duplicates LEGAL
(en.bank.X.noun.wordnet + en.bank.X.noun.wiktionary coexist).  Spelling-
variant groups share their microgloss by design.  Measured on the final
state: 0 duplicate (lemma, source, microgloss) groups in 7,663,951 rows.

MICROGLOSS GOALS (owner 2026-09-08): (1) disambiguate within the lemma
group; (2) human-meaningful, never garbage; (3) Goldilocks length (2-4
discriminating tokens, polysemy-aware budget).

History
-------
  v2.x  create_microgloss_ORIGINAL.py (single file, pre-hill-climb golden:
        _backup_microgloss_20260907)
  v3.0  driver + _archive/gloss_gen.py + _archive/freq_index.py (the
        9-round quality hill-climb: dedup, stopword filters, slash-split,
        Wiktionary/WordNet main-clause extraction, role boost, name
        demotion, short-head + negation + boilerplate fixes).  Golden
        quality: LLM-judge 4.38 avg vs 4.06 baseline.
  v3.1  same algorithm, one file, plus the 2026-09-08 performance fixes
        (see PERF).  Output was byte-identical to v3.0 on identical inputs
        (verified: harness/_verify_parity.py, 0 diffs).
  v3.1.1  accepted quality round A1b (person-detection restricted to
        subject-birth signals: 'born'/year-range in the FIRST sentence, or
        a "(born YYYY)" parenthetical anywhere — deep 'born' mentions were
        wrongly classifying institutions as people and demoting their whole
        lemma sets; judge +0.14 overall, descriptor_structure +0.39) and
        A4 (collision hash suffix [:4] -> [:8]; [:4] produced exactly one
        same-microgloss pair in 7,663,951).  Diffs vs v3.0: 78/7,800, all
        hash-length growth + intended person-fix cases.

PERF (2026-09-08, measured)
---------------------------
The v3.0 run ran at ~103 entries/s on wiktionary (ETA 222m) and would
have taken WEEKS on wikipedia.  Root cause was NOT the quality logic
(simple path: 0.006 ms/entry; complex path < 0.05 ms/entry) but one
accidental O(N^2): every "complex" entry recomputed its polysemy count
by scanning the ENTIRE entry cache (~0.17 s/entry at N=1.47M).
Fixes, all output-identical:
  1. Polysemy counts are precomputed ONCE per source in a single O(N)
     sweep into a Counter keyed (normalize(lemma), source); _generate_one
     does a dict lookup.  Same number, computed once.  (~400x on the
     complex path.)
  2. generic_tokens.json is loaded once at module level instead of once
     PER ENTRY (v3.0 re-opened and JSON-parsed the file 1.47M times —
     and always missed: it looked in _archive/ while the file lives in
     the synapedia root, so the generic-prefix demotion never fired).
     Per owner decision 2026-09-08 the demotion stays INACTIVE
     (_GENERIC_TOKENS_ACTIVE = False) so output is unchanged; flipping
     that one flag activates it (then re-judge before any full run).
  3. Intra-source checkpointing: partial results (pre-collision) are
     flushed to .tmp_mg.db every CKPT_EVERY entries; an interrupted run
     resumes mid-source instead of losing hours.  Collision resolution
     still runs over the COMPLETE source at the end (same as v3.0), and
     final microglosses overwrite the partial rows once the source is
     done.  The per-source "completed" checkpoint format is unchanged
     (wordnet's 185,129 results load exactly as before).
  4. Streaming + slim: entries are read in CHUNK-sized pages (never the
     whole source in RAM), results keep only what collision resolution
     and the final write need (no gloss — glosses for the rare colliding
     buckets are re-fetched read-only at resolution time).  Peak RAM for
     wikipedia drops from ~10+ GB to ~2-3 GB.

FLAG-GATED EXPERIMENTS (judged 2026-09-08 — both REJECTED, kept documented;
flip only with a new A/B judge round, see harness/_judge_*_ab.py):
  _TAIL_ANCHORS_ACTIVE   prepositional-tail anchors ("in [Place]", "by
                         [Artist]") — lost 4.13 vs 3.81 and 4.14 vs 3.97.
  _PAREN_BOOST_ACTIVE    3.5x tier for parenthetical-lemma tokens — lost
                         4.29 vs 4.17 (readability -0.29).

Standing practice (owner-approved 2026-09-08): after ANY change to the
generation logic, run harness/_bench_microgloss.py — the rate is recorded
beside the quality score.  A change that is byte-identical on the parity
sample but slower on the bench is a regression.

Usage:  py -3.12 create_microgloss.py                # full run
        py -3.12 create_microgloss.py --resume       # resume checkpoints
"""

import hashlib
import json
import os
import re
import sqlite3
import sys
import time
import unicodedata
from collections import Counter, defaultdict
from datetime import datetime
from typing import Any, Dict, List, Optional, Set, Tuple

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

HERE = os.path.dirname(os.path.abspath(__file__))

DB = os.path.join(HERE, "synapedia.db")
TEMP_DB = os.path.join(HERE, ".tmp_mg.db")
CHECKPOINT = os.path.join(HERE, ".tmp_mg_checkpoint.json")

SOURCES = ["wordnet", "wiktionary", "wikipedia"]
BATCH_SIZE = 5000          # rows per UPDATE batch in write_to_db
FREQ_SAMPLE = 30_000       # glosses sampled for the frequency index
CKPT_EVERY = 100_000       # flush partial results + progress print cadence
CHUNK = 200_000            # entries fetched per page from synapedia.db


# ═══════════════════════════════════════════════════════════════════════════
# SECTION 1 — FREQUENCY INDEX
# (folded verbatim from _archive/freq_index.py)
# ═══════════════════════════════════════════════════════════════════════════

# Weight thresholds: (percentile_ceiling, weight, label)
FREQ_WEIGHT_TABLE: List[Tuple[float, float, str]] = [
    (0.0005, 3.0, "Very rare: best discriminators"),
    (0.005,  2.0, "Rare: excellent"),
    (0.02,   1.5, "Uncommon: good"),
    (0.10,   1.0, "Moderate: adequate"),
    (0.30,   0.5, "Common: weak"),
    (1.00,   0.1, "Very common: poor"),
]


class FrequencyIndex:
    """
    Term-frequency index built from the Synapedia gloss corpus.

    Call build() once to scan glosses; then call weight(token) to get
    the disambiguation weight for any token.  Rarer tokens get higher
    weights.
    """

    def __init__(self, db_path: str = None):
        self.db_path = db_path or DB
        self.frequencies: Dict[str, int] = {}
        self.total: int = 0
        self.built: bool = False

    # ── public API ────────────────────────────────────────────────────────

    def build(self, sample_limit: int = 100_000) -> int:
        """
        Scan up to *sample_limit* entries and count every token.
        Returns the number of unique tokens indexed.
        """
        conn = sqlite3.connect(self.db_path)
        cur = conn.cursor()
        cur.execute("PRAGMA table_info(synapedia_entry)")
        cols = [r[1] for r in cur.fetchall()]
        lemma_col = "lemma" if "lemma" in cols else "word" if "word" in cols else cols[0]

        cur.execute(f"SELECT {lemma_col}, gloss FROM synapedia_entry LIMIT ?", (sample_limit,))

        c: Counter = Counter()
        for lemma, gloss in cur:
            for tok in self._tokens(gloss or ""):
                c[tok] += 1
            if lemma:
                c[lemma.lower().strip()] += 1

        conn.close()
        self.frequencies = dict(c)
        self.total = sum(self.frequencies.values())
        self.built = True
        return len(self.frequencies)

    def weight(self, token: str) -> float:
        """
        Disambiguation weight for *token*.
        Higher  = rarer  = more discriminative.
        Lower   = common = less discriminative.
        """
        freq = self.frequencies.get(self._clean(token), 1)
        perc = freq / max(self.total, 1)
        for ceiling, w, _ in FREQ_WEIGHT_TABLE:
            if perc <= ceiling:
                return w
        return 0.1

    def percentile(self, token: str) -> float:
        """Return the frequency percentile of *token* (0..1)."""
        freq = self.frequencies.get(self._clean(token), 1)
        return freq / max(self.total, 1)

    # ── internals ─────────────────────────────────────────────────────────

    @staticmethod
    def _clean(t: str) -> str:
        return t.lower().strip(".,;:!?\"'()[]{}")

    @staticmethod
    def _tokens(text: str) -> List[str]:
        out = []
        for t in text.lower().split():
            c = t.strip(".,;:!?\"'()[]{}")
            if len(c) >= 2:
                out.append(c)
        return out


# ═══════════════════════════════════════════════════════════════════════════
# SECTION 2 — GENERATOR
# (folded from _archive/gloss_gen.py; the only functional changes vs v3.0
#  are marked with "v3.1:" and are output-identical — see header)
# ═══════════════════════════════════════════════════════════════════════════

STOPWORDS: Set[str] = {
    "a", "an", "the", "and", "or", "in", "of", "to", "for",
    "on", "at", "by", "with", "from", "as", "is", "was", "it",
    "its", "are", "were", "be", "not", "no", "that", "this",
    "i", "you", "he", "she", "we", "they", "me", "him", "her",
    "us", "them", "my", "your", "his", "our", "their",
    "have", "has", "had", "do", "does", "did", "but", "if",
    "or", "because", "as", "until", "while", "about", "between",
    "through", "during", "before", "after", "above", "below",
    "up", "down", "out", "off", "over", "under", "again",
    "further", "then", "once", "here", "there", "when", "where",
    "why", "how", "all", "each", "every", "both", "few", "more",
    "most", "other", "some", "such", "only", "own", "same",
    "so", "than", "too", "very", "just", "also", "now",
    # v2.3 additions — interrogatives, aux/being verbs, indefinite
    # quantifiers, and generic qualifier adverbs that were leaking into
    # microglosses ("compartment_small_any", "maturity_reached_sexual",
    # "generally_young_woman_rural", "rapidly_rises_something").
    "which", "what", "who", "whom", "whose", "any",
    "been", "being", "having",
    "something", "anything", "nothing", "everything",
    "generally", "especially", "particularly", "typically", "usually",
    "often", "sometimes", "namely", "specifically",
    "can", "could", "may", "might", "must", "shall", "should", "will", "would",
    # v2.4 additions — gloss boilerplate verbs/adverbs that leak into noun
    # microglosses via the rarity score ("consisting_principally",
    # "delivers_electric_chemical_reaction", "movement_like").  These introduce
    # qualifier clauses; they are never the head noun of a sense.
    "consisting", "obtained", "derived", "resulting", "produced", "prepared",
    "formed", "containing", "comprising", "including",
    "delivers", "deliver", "delivered", "serves", "serve", "serving",
    "principally", "essentially", "thereby", "whereby", "thereof",
    "like",
    # v2.5 additions — verb/adverb residuals still leaking ("restricts_freedom",
    # "rapidly_rises", "movement_forth_back").
    "restricts", "restrict", "restricted", "restricting",
    "rapidly", "rapid",
    "forth",
    # v2.6 additions — ordinal number adjectives ("fourth_mayor", "third_king")
    "first", "second", "third", "fourth", "fifth", "sixth", "seventh",
    "eighth", "ninth", "tenth", "eleventh", "twelfth", "thirteenth",
    "fourteenth", "fifteenth", "sixteenth", "seventeenth", "eighteenth",
    "nineteenth", "twentieth",
    # v2.7 — taxonomy terms: "species", "genus", etc. are generic and not
    # useful as microgloss tokens (they leak from "is a species of [X]").
    "species", "genus", "subspecies", "suborder", "subfamily",
    "variety", "form",
    # v2.8 — boilerplate verbs/adverbs I missed: "includes", "according",
    # "numbered", "following", "designed", "constructed", "established",
    # "released", "served", "represents", "featured", "featuring",
    # "consists", "constituted", "encompasses", "covering", "covers",
    "includes", "including", "according", "numbered", "following",
    "designed", "constructed", "established", "released",
    "served", "represents", "featured", "featuring",
    "consists", "constituted", "encompasses", "covering", "covers",
    # v2.9 — verb leakage I missed (adverbs & participles from gloss boilerplate)
    "successfully", "chronicles", "refers", "referred", "regarded",
    "published", "recorded", "produced", "built", "developed",
    "managed", "operated", "admitted", "declined", "contained",
}

WIKT_VERB_PREFIXES: List[str] = [
    "third-person", "simple past", "present participle",
    "past participle", "past tense",
]

# ── British→American spelling map ─────────────────────────────────────────

SPELLING_MAP: Dict[str, str] = {
    "colour": "color", "colours": "colors", "coloured": "colored",
    "colourful": "colorful", "colourless": "colorless",
    "favour": "favor", "favours": "favors", "favoured": "favored",
    "favourite": "favorite", "favourites": "favorites",
    "harbour": "harbor", "harbours": "harbors",
    "honour": "honor", "honours": "honors", "honoured": "honored",
    "labour": "labor", "labours": "labors", "laboured": "labored",
    "behaviour": "behavior", "behaviours": "behaviors",
    "flavour": "flavor", "flavours": "flavors",
    "neighbour": "neighbor", "neighbours": "neighbors",
    "rumour": "rumor", "rumours": "rumors",
    "centre": "center", "centres": "centers", "centred": "centered",
    "theatre": "theater", "theatres": "theaters",
    "metre": "meter", "metres": "meters",
    "litre": "liter", "litres": "liters",
    "calibre": "caliber", "calibres": "calibers",
    "fibre": "fiber", "fibres": "fibers",
    "defence": "defense", "offence": "offense", "licence": "license",
    "practise": "practice",
    "analyse": "analyze", "analysed": "analyzed",
    "criticise": "criticize", "criticised": "criticized",
    "organise": "organize", "organised": "organized", "organisation": "organization",
    "recognise": "recognize", "recognised": "recognized",
    "specialise": "specialize", "specialised": "specialized",
    "civilisation": "civilization", "civilised": "civilized",
    "realise": "realize", "realised": "realized",
    "cancelled": "canceled", "cancelling": "canceling",
    "travelled": "traveled", "travelling": "traveling", "traveller": "traveler",
    "labelled": "labeled", "labelling": "labeling",
    "modelled": "modeled", "modelling": "modeling",
    "focussed": "focused", "focussing": "focusing",
    "marvellous": "marvelous",
    "grey": "gray",
    "programme": "program", "programmes": "programs",
    "catalogue": "catalog", "catalogues": "catalogs",
    "dialogue": "dialog", "dialogues": "dialogs",
    "aluminium": "aluminum",
    "cheque": "check", "cheques": "checks",
    "draught": "draft",
    "jewellery": "jewelry",
    "mould": "mold",
    "moustache": "mustache",
    "pyjamas": "pajamas",
    "sceptical": "skeptical",
    "skilful": "skillful",
    "tyre": "tire", "tyres": "tires",
    "yoghurt": "yogurt",
}

BRITISH_SET: Set[str] = frozenset(SPELLING_MAP.keys())

# v3.1: generic-token demotion is INACTIVE by owner decision (2026-09-08).
# v3.0 intended to demote generic structural prefixes ("plural", "alternative",
# ...) to a suffix position, but the per-entry loader looked for
# generic_tokens.json in _archive/ (FileNotFoundError → empty set), so the
# demotion never fired ONCE — in the golden baseline and in v3.0 alike.
# To keep output byte-identical, the set stays EMPTY here; flip
# _GENERIC_TOKENS_ACTIVE to True to activate (then LLM-judge before any
# full run — it CHANGES output).
_GENERIC_TOKENS_ACTIVE = False
_GENERIC: Set[str] = set()
if _GENERIC_TOKENS_ACTIVE:
    try:
        with open(os.path.join(HERE, "generic_tokens.json"), encoding="utf-8") as _f:
            _GENERIC = set(json.load(_f))
    except (FileNotFoundError, json.JSONDecodeError):
        _GENERIC = set()


# v3.1.1: Wikipedia TAIL-ANCHOR catalog (owner directive 2026-09-08:
# "wikipedia has lots of PATTERNS in the opening sentence ... it will be
# helpful if our code makes use of a catalog of patterns we identified").
# Source catalog: "Wikipedia Gloss Pattern Survey" (5,000-gloss survey,
# glean_documentation/ENTITY_RESOLUTION_ESSAY.md §10).  The survey's core
# advice — anchor the category word after "is a/was a" (~60% of entries) —
# was already implemented (role extraction).  The gap this closes: the
# PREPOSITIONAL TAIL ("in [Place]", "by [Artist]", "based in [City]") is
# the second-best disambiguator for the settlement (5.8%) / work (1.5%) /
# structure (1.1%) / organization (0.4%) families and v3.0 dropped it.
# Each pattern: (family, regex ON THE CASE-PRESERVED GLOSS — the capture
# is a capitalized proper-noun run, which is the point).
#
# NOTE: this is a QUALITY increment, not a perf fix — it CHANGES output.
# JUDGED AND REJECTED (2026-09-08, two A/B rounds vs baseline, same seeded
# sample, 8-dim rubric): round 1 (blanket 3.0x boost) 4.13 vs 3.81; round 2
# (2.0x so type-first ordering holds) 4.14 vs 3.97, faithfulness -0.57 —
# tail captures that overlap already-structural anchors (Detroit,
# Liechtenstein) demote the baseline's better picks, and the specificity
# gain (+0.17) never outweighs the losses.  The survey's load-bearing
# insight ("is a"-anchor, ~60% of entries) was already implemented.  Flag
# stays False; the catalog is kept as a documented experiment.
_TAIL_ANCHORS_ACTIVE = False

# A1 (2026-09-08): parenthetical-lemma tokens — "Theodore Roosevelt High
# School (Fresno, California)" → fresno/california — get their own 3.5x
# tier.  The parenthetical is Wikipedia's own disambiguator, but at 3.0x it
# lost score races to long pure-gloss tokens via the length bonus
# ("rhs_spanish–american" beat "fresno").  Round-2 judge evidence says
# paren-first shapes ("illinois_theodore") score fine.  Judge-gated A/B.
# A1 (2026-09-08): parenthetical-lemma tokens — "Theodore Roosevelt High
# School (Fresno, California)" → fresno/california — get their own 3.5x
# tier.  JUDGED AND REJECTED: three-arm A/B (same seeded 49-entry
# parenthetical sample, 8-dim rubric): person-fix alone 4.15 → 4.29
# (+0.14, descriptor_structure +0.39), but adding the paren tier dragged
# it back to 4.17 (readability -0.29, descriptor_structure -0.33) — the
# judge prefers type/role words over paren-place tokens.  The REAL fix
# for the class was A1b (person-detection misfire), not the boost.
# Flag stays False; kept as a documented experiment.
_PAREN_BOOST_ACTIVE = False

# A1b (2026-09-08): person detection restricted to subject-birth signals —
# year-ranges / 'born' in the FIRST sentence only, plus '(born YYYY)'
# parenthetical anywhere.  Judge-gated three-arm A/B.
_PERSON_FIRST_SENTENCE_ACTIVE = True

_WIKI_TAIL_PATTERNS = [
    # settlement: "X is a village in [Podlaskie Voivodeship]" (5.8%)
    ("settlement", re.compile(
        r'\b(?:is|was)\s+an?\s+(?:commune|town|village|city|municipality|'
        r'settlement|hamlet|locality|urban area|rural community)\b'
        r'[^.;]{0,120}?\b(?:in|of)\s+(?:the\s+)?'
        r'([A-Z][\w\'\-]*(?:\s+[A-Z][\w\'\-]*){0,2})')),
    # structure: "X is a railway station in [Reading]" (1.1%)
    ("structure", re.compile(
        r'\b(?:is|was)\s+an?\s+(?:railway|railroad|metro|subway)\s+'
        r'(?:station|halt|stop|bridge|tunnel|viaduct)\b'
        r'[^.;]{0,120}?\b(?:in|on)\s+(?:the\s+)?'
        r'([A-Z][\w\'\-]*(?:\s+[A-Z][\w\'\-]*){0,2})')),
    # work: "X is a song by [Artist]" (1.5%)
    ("work", re.compile(
        r'\b(?:is|was)\s+an?\s+(?:song|album|film|single|video game|novel|'
        r'play|opera|television series|TV series|short story)\b'
        r'[^.;]{0,60}?\bby\s+'
        r'([A-Z][\w\'\-]*(?:\s+[A-Z][\w\'\-]*){0,2})')),
    # organization: "X is a company based in [City]" (0.4%)
    ("organization", re.compile(
        r'\b(?:is|was)\s+an?\s+(?:company|corporation|organization|'
        r'organisation|agency|airline|record label|manufacturer|studio|bank)\b'
        r'[^.;]{0,120}?\b(?:based|headquartered|located)\s+in\s+'
        r'([A-Z][\w\'\-]*(?:\s+[A-Z][\w\'\-]*){0,2})')),
]


def americanish_spelling(lemma: str) -> str:
    """Normalise a lemma to US-preferring spelling for variant detection.

    Maps British spellings to American, normalises whitespace/hyphens,
    strips diacritics. Two lemmas that differ only by British/American
    spelling or diacritics will produce the same key.
    """
    # Normalise: lower, strip diacritics
    text = lemma.lower().strip()
    text = unicodedata.normalize("NFKD", text)
    text = text.encode("ascii", "ignore").decode("ascii")
    # Split on whitespace and hyphens (both are word separators in lemmas)
    words = re.split(r"[\s\-_]+", text)
    # Map British→American spelling
    normalized = [SPELLING_MAP.get(w, w) for w in words if w]
    return " ".join(normalized)


def is_spelling_variant_group(group: List[Dict]) -> Optional[str]:
    """Check if all entries in a group are spelling variants of the same concept.

    Returns the canonical (Americanised) spelling key if they are variants,
    or None if they are truly different concepts.

    Only fires when the lemmas are DIFFERENT strings but their Americanised
    forms are the SAME. If all lemmas are already identical, they're not
    spelling variants — they're the same lemma with different senses.
    """
    if len(group) <= 1:
        return None
    # Get the raw lemma strings (not normalised)
    raw_lemmas = set()
    for r in group:
        lemma = r.get("lemma", "") or r.get("word", "") or ""
        raw_lemmas.add(lemma.lower().strip())
    # If all lemmas are already identical, this is a polysemy group, not variants
    if len(raw_lemmas) == 1:
        return None
    # Now check if Americanised forms converge
    keys = set()
    for r in group:
        lemma = r.get("lemma", "") or r.get("word", "") or ""
        keys.add(americanish_spelling(lemma))
    if len(keys) == 1:
        return next(iter(keys))
    return None

DEFAULT_PARAMS: Dict[str, Any] = {
    "max_tokens": 4,
    "min_tokens": 2,
    "uniqueness_weight": 0.4,
    "readability_weight": 0.2,
    "min_token_length": 2,
    "freq_weight_enabled": True,
}


# ── Public helpers ────────────────────────────────────────────────────────

def normalize(text: str) -> str:
    """Lower-case, NFC-normalise, strip, swap hyphens for underscores."""
    return unicodedata.normalize("NFC", text.lower().strip()).replace("-", "_")


def split_tokens(text: str) -> List[str]:
    """
    Split into lower-case tokens.

    Strips common punctuation. Preserves non-ASCII characters (umlauts,
    diacritics, etc.). Filters stopwords. Minimum length 2.
    """
    out = []
    for raw in text.lower().split():
        for part in raw.split("/"):
            # Strip punctuation but keep internal apostrophes/hyphens
            c = part.strip(".,;:!?\"'()[]{}«»<>„“”‘’")
            # Strip leading/trailing special chars that might remain
            c = c.lstrip("¿¡").rstrip(".,;:!?")
            if len(c) >= 2 and c not in STOPWORDS:
                out.append(c)
    return out


# ── Source-specific token extraction ──────────────────────────────────────

# ── Wikipedia title pattern extraction ─────────────────────────────────────

# Parenthetical disambiguation: "Name (category)"
_PAREN_PATTERN = re.compile(r'^(.+?)\s*\(([^)]+)\)\s*$')

# Comma pattern: "Surname, Given Name"
_COMMA_PATTERN = re.compile(r'^([^,]+),\s*(.+)$')

# Year in gloss: birth-death or single year
_YEAR_PATTERN = re.compile(r'\b(\d{4})\s*[–\-]\s*(\d{4})\b')
_SINGLE_YEAR = re.compile(r'\b(\d{4})\b')

# Binomial scientific-name detector: "Clivipollia fragaria", "Conogethes ersealis"
_BINOMIAL = re.compile(r'^[A-Z][a-z\-]+\s[a-z][a-z\-]+$')

# Role-clause boundary: stop the "was/is a ..." role phrase before these
# (relative-clause participles and other trailing qualifiers) so we do not
# boost noise like "starring" / "George" in "is a 1967 Western starring George".
_ROLE_BOUNDARY = re.compile(
    r'\b(starring|directed|written|featuring|released|founded|based|located|'
    r'created|produced|played|coached|managed|born|known|which|who|that|,)\b'
)

def _extract_wikipedia(entry: Dict) -> List[str]:
    """Wikipedia-specific token extraction with title pattern exploitation.

    Wikipedia has rich title structures that carry semantic information:

    1. Parenthetical: "Name (category)" — category is a strong disambiguator
    2. Comma: "Surname, Given Name" — surname is a key identifier
    3. "was a"/"is a" role extraction — the descriptor clause after the verb
    4. Year ranges in gloss — birth/death dates
    5. Head noun extraction from multi-word titles

    These structural tokens are prepended to standard gloss tokens so they
    get priority in the frequency-weighted selection.
    """
    lemma = (entry.get("lemma") or "").strip()
    gloss = (entry.get("gloss") or "").strip()
    if not gloss:
        return []

    structural_tokens = []  # High-priority tokens from title structure
    gloss_tokens = split_tokens(gloss)

    # ── 1. Parenthetical disambiguation ──
    # "Name (category)" → extract "category" as a structural token
    m = _PAREN_PATTERN.match(lemma)
    if m:
        base_name = m.group(1).strip()
        category = m.group(2).strip()
        # Normalise the category and add as a high-priority token
        cat_tokens = split_tokens(category)
        added_paren = []
        for ct in cat_tokens:
            if ct not in structural_tokens and ct not in STOPWORDS:
                structural_tokens.append(ct)
                added_paren.append(ct)
        if added_paren:
            entry["_paren_tokens"] = added_paren

    # ── 2. Comma pattern ──
    # "Surname, Given Name" → the surname (before comma) is a key identifier
    m = _COMMA_PATTERN.match(lemma)
    if m:
        surname = m.group(1).strip()
        given_name = m.group(2).strip()
        surname_tokens = split_tokens(surname)
        for st in surname_tokens:
            if st not in structural_tokens and st not in STOPWORDS:
                structural_tokens.append(st)

    # ── 3. "was a" / "is a" role extraction ──
    # "X was a French military leader" → extract "military" and "leader"
    # These are high-value descriptor tokens
    gloss_lower = gloss.lower()
    role_match = re.search(r'\b(?:was|is|were)\s+(?:a(?:n)?\s+)?(\w+(?:\s+\w+){0,3})', gloss_lower)
    if role_match:
        role_phrase = role_match.group(1).strip()
        # cut at the role-clause boundary so we don't boost trailing noise
        cut = _ROLE_BOUNDARY.search(role_phrase)
        if cut:
            role_phrase = role_phrase[:cut.start()].strip()
        # Get the key descriptor word(s) — usually the last word or the first adjective+noun
        role_words = split_tokens(role_phrase)
        for rw in role_words:
            if rw not in structural_tokens and rw not in STOPWORDS:
                # Only add if it's also in the gloss tokens (ensures relevance)
                if rw in gloss_tokens:
                    structural_tokens.append(rw)

    # ── 3b. Binomial species-type extraction — scientific names like
    # "Clivipollia fragaria" need the TYPE ("sea snail"), not the binomial
    # ("clivipollia_species").  Detect the type from "is a species of X" AND
    # from "is a X" (where the lemma is a binomial scientific name).
    type_tokens: List[str] = []
    # Pattern A: "is a species of [X]" → X is the type ("sea snail")
    sp_m = re.search(
        r'\bis\s+a(?:n)?\s+(?:genus|species|subspecies|suborder|family|'
        r'subfamily|tribe|variety|form)\s+of\s+(\w+(?:\s+\w+){0,2})',
        gloss_lower)
    if sp_m:
        type_tokens = split_tokens(sp_m.group(1).strip())
    # Pattern B: "is a [type]" where lemma is a scientific binomial
    # e.g. "Conogethes ersealis is a moth in the family Crambidae"
    # → type = first word(s) after "is a/an"
    is_binomial = bool(_BINOMIAL.match(lemma))
    if is_binomial and not type_tokens:
        m = re.search(r'\bis\s+a(?:n)?\s+(\w+(?:\s+\w+){0,1})', gloss_lower)
        if m:
            type_tokens = split_tokens(m.group(1).strip())
    # Boost the type tokens and skip head-noun extraction for species
    if type_tokens:
        for tw in type_tokens:
            if tw not in structural_tokens and tw not in STOPWORDS and tw in gloss_tokens:
                structural_tokens.append(tw)
        entry["_skip_head_noun"] = True

    # ── 3c. "YYYY in [Place]" pattern — year-led entries like "1994 in Taiwan"
    # have gloss "Events from the year 1994 in Taiwan" → the first gloss word
    # is the entry TYPE ("events", "television", "sports", etc.).
    if re.match(r'^\d{4}\s+in\s+\w+', lemma):
        for gt in gloss_tokens:
            if gt not in structural_tokens and gt not in STOPWORDS and len(gt) >= 3:
                structural_tokens.append(gt)
                break

    # ── 3d. "List of [X]" pattern — "List of mountains of La Gomera" → TYPE
    # is "mountains" (the kind of list), not "La Gomera" (the location).
    # The head-noun extraction (Pattern 5) wrongly gets the last placename.
    list_m = re.match(r'^(?:This\s+is\s+)?a\s+list\s+of\s+(\w+(?:\s+\w+){0,2})', gloss_lower)
    if list_m:
        list_type_words = split_tokens(list_m.group(1).strip())
        for lt in list_type_words:
            if lt not in structural_tokens and lt not in STOPWORDS and lt in gloss_tokens:
                structural_tokens.append(lt)
        entry["_skip_head_noun"] = True

    # ── 3e. Tail anchors (v3.1.1 catalog; see _WIKI_TAIL_PATTERNS) ──
    # The prepositional tail of the pattern sentence — "in [Place]",
    # "by [Artist]", "based in [City]" — is the second-best disambiguator
    # for the settlement/structure/work/organization families (~9% of
    # Wikipedia entries).  One anchor per entry; the captured proper noun
    # is boosted like other structural tokens.
    if _TAIL_ANCHORS_ACTIVE:
        for tail_fam, tail_pat in _WIKI_TAIL_PATTERNS:
            tm = tail_pat.search(gloss)
            if tm:
                tail_tokens = split_tokens(tm.group(1))
                added = []
                for tt in tail_tokens:
                    if (tt not in structural_tokens and tt not in STOPWORDS
                            and tt in gloss_tokens):
                        structural_tokens.append(tt)
                        added.append(tt)
                if added:
                    entry["_tail_family"] = tail_fam
                    # kept SEPARATE: tail tokens get a LOWER structural boost
                    # (2.0x vs 3.0x) so the type word still leads — A/B judge
                    # round 1 showed place-first ordering breaks
                    # descriptor_structure (-0.60).
                    entry["_tail_tokens"] = added
                    break

    # ── 4. Person detection (no date token emitted — birth/death dates are
    # metadata, not microgloss content; "1642_1714_brydges" was word-salad) ──
    # A birth-death year range or a "born" marker means this is a person entry —
    # only then do we demote the lemma's own name tokens (for titles like
    # "Hostile Guns" the name IS the identifier, so keep it).  "born" matches
    # both "(born 1942)" and "(born November 27, 1942)".
    #
    # A1b (2026-09-08): 'born' and year-ranges ANYWHERE in the gloss misfire
    # on institutions whose gloss MENTIONS a person ("named after Roosevelt,
    # who was born...") or a date span ("the 2011–2012 school year") — that
    # demoted the ENTIRE lemma set to 0.6 and let plain noise tokens win
    # (diag: TRHS Fresno → 'rhs_spanish–american').  Subject-birth signals
    # live in the FIRST sentence; the "(born 1942)" parenthetical is
    # unambiguous anywhere.  Sentence split avoids St./Jr./U.S. traps by
    # requiring 3+ word chars before the period.
    if _PERSON_FIRST_SENTENCE_ACTIVE:
        m_sent = re.search(r'(?<=[a-z0-9]{3}[.!?])\s+(?=[A-Z"(])', gloss)
        first_sentence = gloss[:m_sent.start() + 1] if m_sent else gloss
        year_m = _YEAR_PATTERN.search(first_sentence)
        entry["_is_person"] = bool(
            year_m
            or re.search(r'\(\s*born\s', gloss_lower)
            or re.search(r'\bborn\b', first_sentence.lower()))
    else:
        # pre-A1b behavior (judged baseline arm)
        year_m = _YEAR_PATTERN.search(gloss)
        entry["_is_person"] = bool(year_m or re.search(r'\bborn\b', gloss_lower))

    # ── 5. Head noun from multi-word titles ──
    # "University of Oxford" → "Oxford", "French Revolution" → "Revolution"
    # "Battle of Waterloo" → "Waterloo"
    # The last word of a multi-word title is often the head noun.
    # Handle parenthetical lemmas: "7th Frigate Squadron (United Kingdom)"
    # → base name "7th Frigate Squadron" → head "Squadron" — so "squadron"
    # beats the parenthetical category ("kingdom") for "administrative_kingdom".
    head_lemma = lemma
    paren_m = _PAREN_PATTERN.match(lemma)
    if paren_m:
        head_lemma = paren_m.group(1).strip()
    # Strip leading "The " so "The Jets (album)" → "Jets" as head, not "The".
    # Also handles "The Jesters (Memphis band)" → "Jesters".
    head_lemma = re.sub(r'^(?:The|An?)\s+', '', head_lemma, flags=re.I)
    if ' ' in head_lemma and not entry.get("_skip_head_noun", False):
        words = head_lemma.split()
        if len(words) >= 2:
            # For "X of Y" titles, Y is the head
            of_m = re.match(r'^(.+)\s+of\s+(.+)$', head_lemma, re.IGNORECASE)
            if of_m:
                head = of_m.group(2).strip()
            else:
                # Otherwise the last word
                head = words[-1]
            head_tokens = split_tokens(head)
            for ht in head_tokens:
                if ht not in structural_tokens and ht not in STOPWORDS and ht in gloss_tokens:
                    structural_tokens.append(ht)

    # ── 6. First non-stopword from gloss (often a name fragment) ──
    # Wikipedia glosses often start with the subject name repeated
    # "Napoleon Bonaparte was..." → "bonaparte" is valuable.
    # For species entries (_skip_head_noun), skip this — the genus name is
    # already the lemma and doesn't need to be boosted (it would beat the type).
    if not entry.get("_skip_head_noun", False):
        for gt in gloss_tokens:
            if gt not in structural_tokens and gt not in STOPWORDS and len(gt) >= 3:
                structural_tokens.append(gt)
                break

    # ── Combine: structural tokens first (high priority), then rest of gloss ──
    # Structural tokens are already included if they appeared in the gloss
    # Add remaining gloss tokens that aren't already included
    # Stash the PATTERN-derived tokens on the entry so _generate_one can boost
    # them (the deterministic-parser disambiguators for name-collision cases).
    entry["_structural"] = list(structural_tokens)
    for gt in gloss_tokens:
        if gt not in structural_tokens:
            structural_tokens.append(gt)

    return structural_tokens


_CLAUSE_BOUNDARY = re.compile(
    r'\b(which|who|whom|that|especially|generally|typically|particularly|'
    r'primarily|specifically|namely|such as|in order to|used to|used for|'
    r'used in|used as|made of|made from|made with|consisting of|serving as|'
    r'held in|held by|having|located in|located near|known for|found in|'
    r'obtained|derived|resulting|produced|prepared|formed|containing|'
    r'comprising|including|consisting|called)\b'
    r'|[;(\u2014]'
)


def _main_clause_tokens(gloss: str) -> List[str]:
    """Extract tokens from the MAIN clause of a gloss, before the first
    qualifier/parenthetical/relative boundary.

    Fixes the key-token-dropped failure: "A young cat, especially before
    sexual maturity ..." should microgloss "young_cat", not
    "maturity_reached_sexual".  Falls back to the whole gloss when the main
    clause yields fewer than two tokens (adjective lists like "A sweet,
    viscous, gold-colored fluid ...").
    """
    s = gloss.strip()
    # skip a leading parenthetical domain tag: "(biology) the basic unit ..."
    s = re.sub(r'^\([^)]*\)\s*', '', s)
    m = _CLAUSE_BOUNDARY.search(s)
    main = s[:m.start()] if m else s
    toks = split_tokens(main)
    if len(toks) >= 2:
        return toks
    # Head clause is too short (e.g. "a device | that delivers an electric
    # current"): extend with the first complement tokens after the boundary
    # instead of falling back to the whole gloss (which word-salads).
    if m and m.start() > 0:
        comp = split_tokens(s[m.end():])
        toks = toks + comp[:2]
        return toks if toks else split_tokens(gloss)
    return split_tokens(gloss)


def _extract_wiktionary(entry: Dict) -> List[str]:
    """Wiktionary: detect formula patterns."""
    gloss = (entry.get("gloss", "") or "").strip()
    if not gloss:
        return []
    low = gloss.lower()

    # v3.1: _GENERIC is loaded once at module level (see the note there).
    # v3.0 re-opened generic_tokens.json on EVERY entry — and always missed.

    def _safe_prepend(prefix: str, content_tokens: List[str]) -> List[str]:
        """Prepend prefix only if it's not generic, to avoid rubric penalty.

        If the prefix IS generic, append it to the END instead (as a suffix)
        so it still disambiguates but isn't in the prominent front position.
        """
        if prefix.lower() in _GENERIC:
            return content_tokens + [prefix]
        return [prefix] + content_tokens

    if low.startswith("plural of "):
        target = gloss[len("plural of "):].strip()
        extras = split_tokens(gloss)
        result = _safe_prepend("plural", split_tokens(target))
        result.extend(t for t in extras if t.lower() not in {x.lower() for x in result})
        return result
    if low.startswith("alternative form of "):
        target = gloss[len("alternative form of "):].strip()
        return _safe_prepend("alternative", split_tokens(target))
    if low.startswith("alternative spelling of "):
        target = gloss[len("alternative spelling of "):].strip()
        return _safe_prepend("alternative", split_tokens(target))
    for prefix in WIKT_VERB_PREFIXES:
        if low.startswith(prefix):
            rest = gloss[len(prefix):].strip()
            leader = prefix.split()[0]
            if " of " in rest:
                base = rest.split(" of ", 1)[1].strip()
                return _safe_prepend(leader, split_tokens(base))
            else:
                return _safe_prepend(leader, split_tokens(rest))
    if low.startswith("misspelling of "):
        target = gloss[len("misspelling of "):].strip()
        return _safe_prepend("misspelling", split_tokens(target))
    for q in ["archaic", "obsolete"]:
        if low.startswith(f"{q} form of ") or low.startswith(f"{q} spelling of "):
            _, _, rest = low.partition(f"{q} ")
            _, _, target = rest.partition(" of ")
            if target:
                return _safe_prepend(q, split_tokens(target))
    for q in ["comparative", "superlative", "singular"]:
        if low.startswith(f"{q} of "):
            target = gloss[len(f"{q} of "):].strip()
            return _safe_prepend(q, split_tokens(target))
    return _main_clause_tokens(gloss)


def _extract_wordnet(entry: Dict) -> List[str]:
    """WordNet: main-clause gloss tokens + synonyms."""
    tokens = _main_clause_tokens(entry.get("gloss", "") or "")
    syn_json = entry.get("synonyms_json")
    if syn_json:
        try:
            syns = json.loads(syn_json)
            if isinstance(syns, list):
                for s in syns:
                    c = s.lower().strip()
                    if len(c) >= 2 and c not in STOPWORDS:
                        tokens.append(c)
        except (json.JSONDecodeError, TypeError):
            pass
    return tokens


def extract_candidates(entry: Dict) -> List[str]:
    src = (entry.get("source_type") or "").lower()
    if src == "wiktionary":
        toks = _extract_wiktionary(entry)
    elif src == "wordnet":
        toks = _extract_wordnet(entry)
    else:
        toks = _extract_wikipedia(entry)
    # de-duplicate while preserving order (fixes "restricts_restricts",
    # "gambling_gambling", "surface_across_across")
    return list(dict.fromkeys(toks))


# ── Generator ─────────────────────────────────────────────────────────────

class MicroglossGenerator:
    """
    Generate microglosses for Synapedia entries.

    v3.1: the polysemy count per (normalize(lemma), source) is supplied via
    set_poly_counts() (one O(N) sweep — see header) or built lazily from a
    cache injected via set_entries().  v3.0 re-scanned the whole cache per
    complex entry, which was O(N^2) and dominated the runtime.
    """

    def __init__(self,
                 freq_index: FrequencyIndex,
                 params: Dict[str, Any] = None,
                 scorer=None):
        self.fi = freq_index
        self.params = {**DEFAULT_PARAMS, **(params or {})}
        self._cache: List[Dict[str, Any]] = []
        self._poly: Dict[Tuple[str, str], int] = {}
        self.scorer = scorer  # optional (unused by the batch creator)

    def set_entries(self, entries: List[Dict[str, Any]]):
        """Inject a pre-loaded entry list (parity harness / small batches)."""
        self._cache = entries
        self._poly = {}  # rebuilt lazily on first _generate_one

    def set_poly_counts(self, counts: Dict[Tuple[str, str], int]):
        """Inject precomputed polysemy counts (the O(N) sweep)."""
        self._poly = counts
        self._cache = []

    def _ensure_poly(self):
        if not self._poly and self._cache:
            cnt: Counter = Counter()
            for e in self._cache:
                cnt[(normalize(e.get("lemma", "") or ""),
                     (e.get("source_type") or "").lower())] += 1
            self._poly = cnt

    # ── scoring ───────────────────────────────────────────────────────────

    def _cascade_min_len(self, toks: List[str], lemma_norm: str,
                         gloss_len: int = 0) -> int:
        """
        Cascade min_token_length downward until we have at least min_tokens
        candidates, but never below 2 if the gloss has meaningful content (>5 chars).
        """
        min_len = self.params["min_token_length"]
        floor = 2 if gloss_len > 5 else 1
        while min_len >= floor:
            candidates = [t for t in toks
                          if t != lemma_norm
                          and len(t) >= min_len]
            if len(candidates) >= self.params["min_tokens"]:
                return min_len
            min_len -= 1
        return max(min_len, floor)

    def _generate_one(self, entry: Dict, provisional: bool = False) -> Dict:
        lemma = (entry.get("lemma") or "").strip()
        gloss = (entry.get("gloss") or "").strip()
        lemma_norm = normalize(lemma)
        toks = extract_candidates(entry)

        # Cascade min_token_length: try the configured value, then fall back
        min_len = self._cascade_min_len(toks, lemma_norm, len(gloss))

        # pattern-derived tokens (role/parenthetical/year/head noun) are STRONG
        # disambiguators; lemma-derived name tokens are REDUNDANT with the lemma
        pattern_set = set(entry.get("_structural", ()))
        tail_set = set(entry.get("_tail_tokens", ()))
        paren_set = (set(entry.get("_paren_tokens", ()))
                     if _PAREN_BOOST_ACTIVE else set())
        lemma_set = set()
        src = (entry.get("source_type") or "").lower()
        if src in ("", "wikipedia"):
            lemma_lower = lemma.lower()
            for t in toks:
                if t in lemma_lower or lemma_lower.startswith(t):
                    lemma_set.add(t)

        scored: List[Tuple[float, str]] = []
        for t in (t for t in toks if t != lemma_norm and len(t) >= min_len
                  and not re.match(r'^\d{4}[–\-]\d{4}$', t)
                  and not (re.match(r'^\d{4}$', t) and lemma_norm.startswith(t))
                  and not re.match(r'^\d+(?:st|nd|rd|th)$', t)):
            fw = self.fi.weight(t) if self.params["freq_weight_enabled"] else 1.0
            lb = min(2.0, len(t) / 5.0)
            ub = 1.0 if toks.count(t) == 1 else 0.3

            # Structural boost: tokens from title patterns get a bonus.
            # Parenthetical-lemma tokens top the tier (A1, judge-gated):
            # they are Wikipedia's own disambiguator.  Tail anchors (when
            # the catalog is ever re-enabled) sit BELOW the type word.
            if t in lemma_set and entry.get("_is_person", False):
                struct_bonus = 0.6   # person name tokens demoted first
            elif t in paren_set:
                struct_bonus = 3.5   # parenthetical disambiguator: top tier
            elif t in tail_set:
                struct_bonus = 2.0   # tail anchor: informative, not leading
            elif t in pattern_set:
                struct_bonus = 3.0
            else:
                struct_bonus = 1.0

            score = (lb * 0.5 + ub * 0.3 + fw * 0.2) * struct_bonus
            scored.append((score, t))

        scored.sort(key=lambda x: -x[0])

        # Polysemy-aware token count (per-source)
        # v3.1: dict lookup over a precomputed Counter — the v3.0 code
        # re-scanned the ENTIRE cache here for every complex entry (O(N^2)).
        src = (entry.get("source_type") or "").lower()
        self._ensure_poly()
        polysemy = self._poly.get((lemma_norm, src), 0)
        n = max(self.params["min_tokens"],
                min(self.params["max_tokens"],
                    max(2, min(polysemy + 1, 6))))
        selected = [t[1] for t in scored[:n]]
        # Negation: "not detailed or specific" must not read "detailed_specific"
        # (which asserts the opposite).  Keep the "not" marker.
        if re.match(r'^not\b', gloss.strip(), re.IGNORECASE):
            selected = ["not"] + selected
        mg = "_".join(selected) if selected else lemma_norm.replace(" ", "_")

        return {
            "entry_id": entry["entry_id"],
            "lemma": lemma,
            "lemma_norm": lemma_norm,
            "gloss": gloss,
            "tokens": selected,
            "microgloss": mg,
            "polysemy": polysemy,
            "collision": False,
            "source": src,
            "min_len_used": min_len,
        }

    def _generate_one_with_differential(self, entry: Dict,
                                        same_lemma_entries: List[Dict]) -> Dict:
        """
        Generate microgloss using differential boost against same-lemma entries.

        For each candidate token, check how many of the other senses of this
        lemma ALSO contain that token. Tokens shared by multiple senses are
        WEAK discriminators — penalise them. Tokens unique to this entry's
        gloss are STRONG discriminators — boost them.

        (Not used by the batch creator; kept for the two-pass flow.)
        """
        lemma = (entry.get("lemma") or "").strip()
        gloss = (entry.get("gloss") or "").strip()
        lemma_norm = normalize(lemma)

        # Collect all tokens from sibling entries' glosses
        sibling_gloss_tokens: Set[str] = set()
        for sib in same_lemma_entries:
            for token in split_tokens(sib.get("gloss", "") or ""):
                sibling_gloss_tokens.add(token)

        # Extract candidates (source-specific)
        toks = extract_candidates(entry)

        # Cascade min_token_length with floor
        min_len = self._cascade_min_len(toks, lemma_norm, len(gloss))

        scored: List[Tuple[float, str]] = []
        # Identify structural tokens (from title patterns)
        # pattern-derived tokens (role/parenthetical/year/head noun) are STRONG
        # disambiguators; lemma-derived name tokens are REDUNDANT with the lemma
        pattern_set = set(entry.get("_structural", ()))
        tail_set = set(entry.get("_tail_tokens", ()))
        paren_set = (set(entry.get("_paren_tokens", ()))
                     if _PAREN_BOOST_ACTIVE else set())
        lemma_set = set()
        src = (entry.get("source_type") or "").lower()
        if src in ("", "wikipedia"):
            lemma_lower = lemma.lower()
            for t in toks:
                if t in lemma_lower or lemma_lower.startswith(t):
                    lemma_set.add(t)

        for t in (t for t in toks if t != lemma_norm and len(t) >= min_len
                  and not re.match(r'^\d{4}[–\-]\d{4}$', t)
                  and not (re.match(r'^\d{4}$', t) and lemma_norm.startswith(t))
                  and not re.match(r'^\d+(?:st|nd|rd|th)$', t)):
            fw = self.fi.weight(t) if self.params["freq_weight_enabled"] else 1.0
            lb = min(2.0, len(t) / 5.0)
            ub = 1.0 if toks.count(t) == 1 else 0.3

            # DIFFERENTIAL BOOST:
            # If this token appears in sibling glosses, it's a WEAK discriminator
            # If it's unique to this entry, it's a STRONG discriminator
            diff = 0.5 if t in sibling_gloss_tokens else 1.5

            # Structural boost: tokens from title patterns get a bonus.
            # Parenthetical-lemma tokens top the tier (A1, judge-gated):
            # they are Wikipedia's own disambiguator.  Tail anchors (when
            # the catalog is ever re-enabled) sit BELOW the type word.
            if t in lemma_set and entry.get("_is_person", False):
                struct_bonus = 0.6   # person name tokens demoted first
            elif t in paren_set:
                struct_bonus = 3.5   # parenthetical disambiguator: top tier
            elif t in tail_set:
                struct_bonus = 2.0   # tail anchor: informative, not leading
            elif t in pattern_set:
                struct_bonus = 3.0
            else:
                struct_bonus = 1.0

            score = (lb * 0.5 + ub * 0.3 + fw * 0.2) * diff * struct_bonus

            scored.append((score, t))

        scored.sort(key=lambda x: -x[0])

        # Polysemy-aware token count (per-source) — v3.1 Counter lookup
        src = (entry.get("source_type") or "").lower()
        self._ensure_poly()
        polysemy = self._poly.get((lemma_norm, src), 0)
        n = max(self.params["min_tokens"],
                min(self.params["max_tokens"],
                    max(2, min(polysemy + 1, 6))))
        selected = [t[1] for t in scored[:n]]
        # Negation: "not detailed or specific" must not read "detailed_specific"
        # (which asserts the opposite).  Keep the "not" marker.
        if re.match(r'^not\b', gloss.strip(), re.IGNORECASE):
            selected = ["not"] + selected
        mg = "_".join(selected) if selected else lemma_norm.replace(" ", "_")

        return {
            "entry_id": entry["entry_id"],
            "lemma": lemma,
            "lemma_norm": lemma_norm,
            "gloss": gloss,
            "tokens": selected,
            "microgloss": mg,
            "polysemy": polysemy,
            "collision": False,
            "source": src,
            "min_len_used": min_len,
            "differential": True,
        }

    def _resolve_collisions(self, group: List[Dict], gloss_map: Dict[int, str]):
        # Check if this group is a spelling variant group
        canonical_key = is_spelling_variant_group(group)
        if canonical_key:
            # Spelling variants that share the same concept.
            # Keep their microglosses as-is, mark preference for the
            # American/ASCII form, and set canonical_lemma for shared IDs.
            canonical_lemma = canonical_key.replace(" ", "_")
            for r in group:
                r["is_spelling_variant"] = True
                r["canonical_lemma"] = canonical_lemma
                # Determine preference: ASCII + US spelling is preferred
                lemma_check = r.get("lemma", "").lower().replace(" ", "_")
                is_preferred = 1 if lemma_check == canonical_lemma else 0
                # Also check if microgloss tokens contain British spellings
                if is_preferred:
                    for t in r.get("tokens", []):
                        if t.lower() in BRITISH_SET:
                            is_preferred = 0
                            break
                r["is_preferred"] = is_preferred
            return  # Don't try to differentiate spelling variants

        buckets: Dict[str, List[Dict]] = defaultdict(list)
        for r in group:
            buckets[r["microgloss"]].append(r)
        for mg, members in buckets.items():
            if len(members) <= 1:
                continue
            # Resolve by appending differentiating tokens.
            # First member gets the best available token from its gloss.
            # Subsequent members get the next-best or a hash.
            used_extras: List[str] = []
            for m in members:
                m["collision"] = True
                # v3.1: gloss is fetched on demand (read-only) instead of
                # being carried on every result dict.
                m.setdefault("gloss", gloss_map.get(m["entry_id"], ""))
                gloss_toks = split_tokens(m["gloss"])
                existing = set(m["tokens"])
                cand = [t for t in gloss_toks
                        if t not in existing
                        and t not in used_extras
                        and t not in STOPWORDS]
                if cand:
                    extra = min(cand, key=len)
                else:
                    # [:8] hardening (TODO 39a): [:4] produced exactly one
                    # same-microgloss pair in 7,663,951 (wiktionary
                    # "push-and-pull" x2, 1-in-65,536 hex collision).
                    extra = hashlib.sha256(
                        str(m["entry_id"]).encode()).hexdigest()[:8]
                m["tokens"] = m["tokens"] + [extra]
                m["microgloss"] = "_".join(m["tokens"])
                used_extras.append(extra)


# ═══════════════════════════════════════════════════════════════════════════
# SECTION 3 — DRIVER
# ═══════════════════════════════════════════════════════════════════════════

# ── helpers ──────────────────────────────────────────────────────────────────

def sanitize(s: str) -> str:
    """Map any string to a s44-legal field matching [a-z0-9_]+.

    MUST be INJECTIVE: two different lemmas must never yield the same field.

    The previous implementation did `s.encode("ascii", "ignore")`, which
    DELETES every non-ascii character instead of transliterating it, then fell
    back to "unknown" when nothing survived. Measured consequence: 27 distinct
    Shavian letters all produced `en.unknown.sound.x.wiktionary`, 24 Braille
    symbols produced `en.unknown.renders_letter_print.x.wiktionary`, and 15
    Hangul jamo produced `en.unknown.korean_hangul_unicode.noun.wikipedia` -
    22,129 duplicate canonical_ids across 45,742 rows (0.6% of the dictionary)
    sharing one identity each.

    Now any character the ascii fold could not represent is APPENDED as its
    codepoint in hex, so nothing is silently lost and distinct lemmas stay
    distinct. Characters that NFKD decomposed (é -> e + combining acute) are
    NOT counted as lost - the base letter already carries the information, so
    ordinary accented Latin lemmas keep their existing ids unchanged.
    """
    if not s:
        return "unknown"
    raw = s.strip().lower()
    nfkd = unicodedata.normalize("NFKD", raw)
    ascii_part = nfkd.encode("ascii", "ignore").decode("ascii")
    body = re.sub(r"[^a-z0-9_]", "_", ascii_part)
    body = re.sub(r"_+", "_", body).strip("_")

    # Characters the ascii fold discarded, EXCLUDING combining marks (those
    # are the residue of a decomposition that already kept its base letter).
    lost = [c for c in nfkd
            if not c.isascii() and not unicodedata.combining(c)]
    if not lost:
        return body or "unknown"
    suffix = "u" + "_".join(f"{ord(c):x}" for c in lost)
    return f"{body}_{suffix}" if body else suffix


def build_canonical_id(lemma: str, mg: str,
                       pos_ud: str = None, src: str = None) -> str:
    """en.{lemma}.{microgloss}.{pos}.{namespace}  (owner spec 2026-09-08).

    namespace is the SOURCE name — wordnet | wiktionary | wikipedia — with
    NO 'synapedia_' prefix (v3.0's prefix said the container twice and
    diverged from the 7.6M provisional ids already in the dictionary).
    Cross-namespace duplicates are legal by design: the namespace segment
    keeps en.bank.X.noun.wordnet and en.bank.X.noun.wiktionary distinct.
    """
    return (f"en.{sanitize(lemma)}.{sanitize(mg) or sanitize(lemma)}."
            f"{sanitize(pos_ud) or 'unknown'}.{sanitize(src) or 'unknown'}")


def checkpoint_get(src: str) -> int:
    if os.path.exists(CHECKPOINT):
        with open(CHECKPOINT) as f:
            return json.load(f).get("completed", {}).get(src, 0)
    return 0


def checkpoint_set(src: str, count: int):
    cp = {"completed": {}}
    if os.path.exists(CHECKPOINT):
        with open(CHECKPOINT) as f:
            cp = json.load(f)
    cp.setdefault("completed", {})[src] = count
    with open(CHECKPOINT, "w") as f:
        json.dump(cp, f)


def checkpoint_del():
    if os.path.exists(CHECKPOINT):
        os.remove(CHECKPOINT)


def ro_connect():
    """Read-only connection to synapedia.db (house rule: never written
    except by the final write_to_db step below, which is this script's
    entire purpose)."""
    conn = sqlite3.connect(f"file:{DB}?mode=ro", uri=True)
    conn.text_factory = lambda b: b.decode("utf-8", "replace")
    return conn


def count_lemmas(src: str) -> Dict[Tuple[str, str], int]:
    """One O(N) sweep: polysemy count per (normalize(lemma), source).

    Replaces v3.0's per-complex-entry full-cache scan (the O(N^2) that made
    the run 100x too slow).  Same numbers, computed once.
    """
    conn = ro_connect()
    cur = conn.cursor()
    cur.execute(
        "SELECT lemma, source_type FROM synapedia_entry "
        "WHERE source_type=? AND gloss IS NOT NULL AND gloss != ''", (src,))
    cnt: Dict[Tuple[str, str], int] = {}
    for lemma, st in cur:
        key = (normalize(lemma or ""), (st or "").lower())
        cnt[key] = cnt.get(key, 0) + 1
    conn.close()
    return cnt


def iter_source(src: str, skip_ids: Set[int] = None):
    """Stream a source's entries in CHUNK-sized pages, ordered by entry_id.
    Never holds the whole source in RAM (v3.0 loaded all 6M wikipedia rows
    up front)."""
    skip = skip_ids or set()
    last = 0
    keys = ["entry_id", "lemma", "pos_ud", "gloss", "source_type",
            "pos_original", "synonyms_json"]
    while True:
        conn = ro_connect()
        cur = conn.cursor()
        cur.execute(
            "SELECT entry_id, lemma, pos_ud, gloss, source_type, pos_original, synonyms_json "
            "FROM synapedia_entry WHERE source_type=? AND gloss IS NOT NULL AND gloss != '' "
            "AND entry_id > ? ORDER BY entry_id LIMIT ?", (src, last, CHUNK))
        rows = cur.fetchall()
        conn.close()
        if not rows:
            break
        for r in rows:
            last = r[0]
            if last in skip:
                continue
            yield dict(zip(keys, r))
        if len(rows) < CHUNK:
            break


def _is_complex(entry: dict) -> bool:
    """Gate: does this entry need the full extraction pipeline?
    ~80% of entries are simple (basic tokenization + frequency score is enough)."""
    lemma = entry.get("lemma", "")
    gloss = entry.get("gloss", "")
    if not gloss or len(gloss.split()) < 3:
        return False  # too short to have patterns
    # Parenthetical lemma → needs parenthetical extraction
    if "(" in lemma:
        return True
    # "List of" → needs list pattern
    if lemma.startswith("List of"):
        return True
    # Year-leading → needs year filter
    if re.match(r'^\d{4}\s', lemma):
        return True
    # "is a / was a / were a" role → needs role extraction
    if re.search(r'(?:is|was|were)\s+(?:an?\s+)?', gloss, re.I) and \
       re.search(r'\b(?:is|was|were)\s+(?:an?\s+)?\w+', gloss, re.I):
        return True
    # Scientific binomial → needs species-type extraction
    if re.match(r'^[A-Z][a-z]+\s[a-z]+', lemma):
        return True
    return False


def _simple_generate(entry: dict, fi: FrequencyIndex) -> dict:
    """Fast path: tokenize, score by length+rarity, pick top 2-4."""
    gloss = entry.get("gloss", "")
    lemma = entry.get("lemma", "")
    lemma_norm = normalize(lemma)
    tokens = split_tokens(gloss)
    scored = []
    for t in tokens:
        if t != lemma_norm and len(t) >= 3:
            fw = fi.weight(t) if fi else 0.5
            lb = min(2.0, len(t) / 5.0)
            score = lb * 0.6 + fw * 0.4
            scored.append((score, t))
    scored.sort(key=lambda x: -x[0])
    selected = [t for _, t in scored[:4]]
    mg = "_".join(selected) if selected else lemma_norm.replace(" ", "_")
    return {
        "entry_id": entry["entry_id"],
        "lemma": lemma,
        "lemma_norm": lemma_norm,
        "gloss": gloss,
        "tokens": selected,
        "microgloss": mg,
        "polysemy": 1,
        "collision": False,
        "source": entry.get("source_type", "") or entry.get("source", ""),
        "pos_ud": entry.get("pos_ud", ""),
    }


def fetch_glosses(entry_ids: List[int]) -> Dict[int, str]:
    """Read-only gloss fetch for collision resolution (v3.1: results no
    longer carry glosses; only genuinely-colliding members need theirs)."""
    out: Dict[int, str] = {}
    conn = ro_connect()
    cur = conn.cursor()
    for i in range(0, len(entry_ids), 900):
        part = entry_ids[i:i + 900]
        q = ("SELECT entry_id, gloss FROM synapedia_entry WHERE entry_id IN (%s)"
             % ",".join("?" * len(part)))
        cur.execute(q, part)
        for eid, gloss in cur.fetchall():
            out[eid] = gloss or ""
    conn.close()
    return out


def resolve_collisions(results: List[dict]) -> List[dict]:
    """Collision resolution over a COMPLETE source's results (same grouping
    and semantics as v3.0's generate_all): group by normalize(lemma)+source,
    spelling-variant groups share, true collisions get a differentiating
    token appended."""
    gen = _COLLISION_GEN
    groups: Dict[str, List[dict]] = defaultdict(list)
    for r in results:
        groups[f"{normalize(r['lemma'])}|{r.get('source', '')}"].append(r)

    # v3.1: prefetch glosses ONLY for members of colliding buckets
    need = []
    for group in groups.values():
        if is_spelling_variant_group(group):
            continue
        buckets: Dict[str, List[dict]] = defaultdict(list)
        for r in group:
            buckets[r["microgloss"]].append(r)
        for members in buckets.values():
            if len(members) > 1:
                need.extend(m["entry_id"] for m in members)
    gloss_map = fetch_glosses(sorted(set(need))) if need else {}

    for group in groups.values():
        gen._resolve_collisions(group, gloss_map)
    return results


# module-level generator used only for collision resolution
_COLLISION_GEN = MicroglossGenerator(FrequencyIndex(DB))


def generate_source(src: str, fi: FrequencyIndex, temp_conn) -> List[dict]:
    """Generate one source end-to-end with mid-source checkpointing.

    Returns the source's slim results (post-collision-resolution):
    entry_id / microgloss / lemma / pos_ud / source.
    """
    n_done_ckpt = checkpoint_get(src)
    if n_done_ckpt > 0:
        cur = temp_conn.cursor()
        cur.execute("SELECT entry_id, microgloss, lemma, pos_ud FROM tmp_mg WHERE source=?", (src,))
        rows = cur.fetchall()
        print(f"  [{src}] checkpoint found ({n_done_ckpt}); loaded {len(rows)} results.")
        return [{"entry_id": r[0], "microgloss": r[1], "lemma": r[2],
                 "source": src, "pos_ud": r[3] or ""} for r in rows]

    gen = MicroglossGenerator(fi)
    gen.set_poly_counts(count_lemmas(src))

    # partial resume: rows already generated (pre-collision) in tmp_mg
    cur = temp_conn.cursor()
    cur.execute("SELECT entry_id, microgloss, lemma, pos_ud, tokens_json, is_preferred "
                "FROM tmp_mg WHERE source=?", (src,))
    done_rows = cur.fetchall()
    done_ids = {r[0] for r in done_rows}
    results: List[dict] = []
    for r in done_rows:
        tokens = json.loads(r[4]) if r[4] else r[1].split("_")
        results.append({"entry_id": r[0], "microgloss": r[1], "lemma": r[2],
                        "tokens": tokens, "source": src, "pos_ud": r[3] or "",
                        "is_preferred": r[5],
                        "collision": False})
    if done_rows:
        print(f"  [{src}] resuming mid-source: {len(done_rows):,} results restored")

    pending: List[dict] = []

    def flush_pending():
        if not pending:
            return
        cur.executemany(
            "INSERT OR REPLACE INTO tmp_mg "
            "(entry_id, source, microgloss, lemma, pos_ud, tokens_json) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            [(r["entry_id"], src, r["microgloss"], r["lemma"],
              r.get("pos_ud", ""), json.dumps(r.get("tokens", [])))
             for r in pending])
        temp_conn.commit()
        pending.clear()

    total_done = len(done_ids)
    n_print = (total_done // CKPT_EVERY + 1) * CKPT_EVERY
    t0 = time.time()
    n_new = 0
    for entry in iter_source(src, skip_ids=done_ids):
        if _is_complex(entry):
            r = gen._generate_one(entry, provisional=False)
        else:
            r = _simple_generate(entry, fi)
        # v3.1 fix: _generate_one (complex path) never carried pos_ud, so
        # every complex entry's canonical_id got the POS segment 'unknown'.
        # pos_ud lives on the entry — attach it here (no-op for simple).
        r.setdefault("pos_ud", entry.get("pos_ud", "") or "")
        results.append(r)
        pending.append(r)
        n_new += 1
        total_done += 1
        if len(pending) >= CKPT_EVERY:
            flush_pending()
            print(f"    ... {total_done:,} generated (checkpoint flushed)")
        if total_done >= n_print or n_new == 0:
            elapsed = time.time() - t0
            rate = n_new / max(elapsed, 0.001)
            print(f"    {total_done:,}  {rate:,.0f}/s")
            n_print += CKPT_EVERY
    flush_pending()

    print(f"  [{src}] generated {n_new + len(done_rows):,}; resolving collisions ...")
    results = resolve_collisions(results)

    # rewrite the source's rows as FINAL (post-collision) slims
    cur.execute("DELETE FROM tmp_mg WHERE source=?", (src,))
    cur.executemany(
        "INSERT INTO tmp_mg (entry_id, source, microgloss, lemma, pos_ud, is_preferred) "
        "VALUES (?, ?, ?, ?, ?, ?)",
        [(r["entry_id"], src, r["microgloss"], r["lemma"], r.get("pos_ud", ""),
          r.get("is_preferred")) for r in results])
    temp_conn.commit()
    checkpoint_set(src, len(results))
    print(f"  [{src}] checkpoint saved ({len(results):,})")

    # slim for the caller (drop tokens — collision resolution is done);
    # is_preferred (spelling variants) passes through for the write step
    return [{"entry_id": r["entry_id"], "microgloss": r["microgloss"],
             "lemma": r["lemma"], "source": src, "pos_ud": r.get("pos_ud", ""),
             "is_preferred": r.get("is_preferred")}
            for r in results]


def process_source(src: str, fi: FrequencyIndex, temp_conn) -> List[dict]:
    part = generate_source(src, fi, temp_conn)
    print(f"  [{src}] {len(part):,}  (running total: {len(part):,})")
    return part


# ── database write ───────────────────────────────────────────────────────────

def write_to_db(all_results: list):
    print(f"\n{'─' * 60}")
    print("Writing microglosses to synapedia.db ...")
    conn = sqlite3.connect(DB)
    cur = conn.cursor()
    total = len(all_results)
    t0 = datetime.now()

    sql = """
        UPDATE synapedia_entry
        SET microgloss = ?, canonical_id = ?, embedding_text = ?,
            is_microgloss_provisional = 0, microgloss_source = 'gloss_gen_v3',
            embedding_text_needs_rebuild = 0
        WHERE entry_id = ?
    """
    batch = []
    for r in all_results:
        mg = r["microgloss"]
        lem = r.get("lemma", "")
        pos_ud = r.get("pos_ud", "")
        src = r.get("source", r.get("source_type", ""))
        cid = build_canonical_id(lem, mg, pos_ud, src)
        embed = f"{lem}: {mg}" if mg else lem
        batch.append((mg, cid, embed, r["entry_id"]))

    n = 0
    for i in range(0, len(batch), BATCH_SIZE):
        cur.executemany(sql, batch[i:i + BATCH_SIZE])
        conn.commit()
        n += min(BATCH_SIZE, len(batch) - i)
        elapsed = (datetime.now() - t0).total_seconds()
        rate = n / max(elapsed, 0.001)
        print(f"    {n:,}/{total:,}  {rate:,.0f} entries/s  \r", end="")
    print(f"\n    wrote {n:,} entries in {(datetime.now() - t0).total_seconds():.1f}s")

    # ── is_preferred: spelling-variant preference (owner doctrine
    # 2026-09-08: US-focused — en-GB/en-US pairs like centre/center,
    # naive/naïve share their microgloss; is_preferred=1 marks the
    # US/ASCII form so search makes a consistent choice).  Targeted
    # UPDATE: variant-group members ONLY — every other row keeps the
    # is_preferred value it already has. ──
    variant_rows = [(r["is_preferred"], r["entry_id"]) for r in all_results
                    if r.get("is_preferred") is not None]
    if variant_rows:
        cur.executemany("UPDATE synapedia_entry SET is_preferred=? WHERE entry_id=?",
                        variant_rows)
        conn.commit()
        print(f"    is_preferred: {len(variant_rows):,} spelling-variant rows updated "
              f"({sum(1 for v, _ in variant_rows if v):,} preferred)")
    conn.close()


# ── main ─────────────────────────────────────────────────────────────────────

def main():
    resume = "--resume" in sys.argv
    print("=" * 60)
    print("  Create microglosses — full synapedia (v3.1, self-contained)")
    print("=" * 60)
    print(f"  resume={resume}  sources: {SOURCES}")
    if not _GENERIC_TOKENS_ACTIVE:
        print("  note: generic-token demotion INACTIVE (documented decision "
              "2026-09-08; output identical to v3.0)")
    print()

    temp_conn = sqlite3.connect(TEMP_DB)
    temp_conn.execute("""
        CREATE TABLE IF NOT EXISTS tmp_mg (
            entry_id INTEGER PRIMARY KEY, source TEXT,
            microgloss TEXT, lemma TEXT, pos_ud TEXT
        )
    """)
    # v3.1: partial-resume cache needs the pre-collision tokens + the
    # post-resolution variant preference
    try:
        temp_conn.execute("ALTER TABLE tmp_mg ADD COLUMN tokens_json TEXT")
    except sqlite3.OperationalError:
        pass  # column already exists
    try:
        temp_conn.execute("ALTER TABLE tmp_mg ADD COLUMN is_preferred INTEGER")
    except sqlite3.OperationalError:
        pass  # column already exists
    temp_conn.commit()

    # Build frequency index (shared across all sources)
    print("Building frequency index ...")
    fi = FrequencyIndex(DB)
    fi.build(sample_limit=FREQ_SAMPLE)
    print("  done")

    all_results = []
    for src in SOURCES:
        part = process_source(src, fi, temp_conn)
        all_results.extend(part)
        print(f"  [{src}] {len(part):,}  (running total: {len(all_results):,})")

    temp_conn.close()

    print(f"\n{'─' * 60}")
    print(f"Total: {len(all_results):,} microglosses")
    for src in SOURCES:
        n = sum(1 for r in all_results if r.get("source") == src)
        print(f"  {src}: {n:,}")

    write_to_db(all_results)
    checkpoint_del()
    print("\nDone.")
    print("Golden copy (untouched): _backup_microgloss_20260907")
    print("Pre-perf backup: _backup_pre_perf_20260908")


if __name__ == "__main__":
    main()
