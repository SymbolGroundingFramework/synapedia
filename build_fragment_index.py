#!/usr/bin/env python3
"""
build_fragment_index.py — Build fragment, alias, and gloss index tables for Synapedia Search v3.

Creates FIVE index tables that enable fast lookup without loading all embeddings into RAM:

  1. lemma_fragment:         Exact word fragments from every lemma
  2. lemma_fragment_stemmed: Porter-stemmed word fragments from every lemma
  3. lemma_alias:            Rule-based aliases + synonym aliases
  4. gloss_fragment:         Exact word fragments from every entry's gloss text
  5. microgloss_fragment:    Exact word fragments from every entry's microgloss text

NEW in v4: Gloss and microgloss fragment indexes (--with-gloss, enabled by default).
These let you search for phrases like "hand tool" and find entries whose *gloss* contains
"hand‑powered tool", even if the lemma is "screwdriver".

Usage:
    # Full rebuild with synonmys + gloss (RECOMMENDED)
    python build_fragment_index.py --db synapedia.db

    # Without gloss fragments (faster build, only lemma fragments)
    python build_fragment_index.py --db synapedia.db --no-gloss

    # Without synonyms (faster build)
    python build_fragment_index.py --db synapedia.db --no-synonyms

    # Incremental update (gloss is off by default for incremental; use --include-gloss)
    python build_fragment_index.py --db synapedia.db --entry-ids 12345,67890 --include-gloss

    # Stats (includes new gloss tables)
    python build_fragment_index.py --db synapedia.db --stats

    # Self-test on tiny in-memory corpus
    python build_fragment_index.py --self-test
"""

import argparse
import json
import re
import sqlite3
import sys
import time
import unicodedata
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

# Windows console defaults to cp1252, which cannot encode '→' (U+2192), '‑'
# (U+2011) and the microglosses' accented text. Without this, --self-test dies
# with UnicodeEncodeError part-way through printing results that already
# succeeded - a real capability being reported as a failure.
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

# =====================================================================
# Porter stemmer (inline from bm25_score.py)
# =====================================================================

_VOWELS = set("aeiou")


def _is_consonant(word, i):
    ch = word[i]
    if ch in _VOWELS:
        return False
    if ch == "y":
        return True if i == 0 else not _is_consonant(word, i - 1)
    return True


def _measure(stem):
    m = 0
    n = len(stem)
    i = 0
    while i < n and _is_consonant(stem, i):
        i += 1
    while i < n:
        while i < n and not _is_consonant(stem, i):
            i += 1
        if i >= n:
            break
        while i < n and _is_consonant(stem, i):
            i += 1
        m += 1
    return m


def _contains_vowel(stem):
    for i in range(len(stem)):
        if not _is_consonant(stem, i):
            return True
    return False


def _ends_double_consonant(word):
    n = len(word)
    if n < 2:
        return False
    if word[-1] != word[-2]:
        return False
    return _is_consonant(word, n - 1)


def _ends_cvc(word):
    n = len(word)
    if n < 3:
        return False
    if not _is_consonant(word, n - 3):
        return False
    if _is_consonant(word, n - 2):
        return False
    if not _is_consonant(word, n - 1):
        return False
    if word[-1] in ("w", "x", "y"):
        return False
    return True


def porter_stem(word):
    if len(word) <= 2:
        return word

    if word.endswith("sses"):
        word = word[:-2]
    elif word.endswith("ies"):
        word = word[:-2]
    elif word.endswith("ss"):
        pass
    elif word.endswith("s"):
        word = word[:-1]

    flag_1b = False
    if word.endswith("eed"):
        stem = word[:-3]
        if _measure(stem) > 0:
            word = word[:-1]
    elif word.endswith("ed"):
        stem = word[:-2]
        if _contains_vowel(stem):
            word = stem
            flag_1b = True
    elif word.endswith("ing"):
        stem = word[:-3]
        if _contains_vowel(stem):
            word = stem
            flag_1b = True

    if flag_1b:
        if word.endswith(("at", "bl", "iz")):
            word = word + "e"
        elif _ends_double_consonant(word) and not word.endswith(("l", "s", "z")):
            word = word[:-1]
        elif _measure(word) == 1 and _ends_cvc(word):
            word = word + "e"

    if word.endswith("y"):
        stem = word[:-1]
        if _contains_vowel(stem):
            word = stem + "i"

    step2_map = [
        ("ational", "ate"), ("tional", "tion"), ("enci", "ence"),
        ("anci", "ance"), ("izer", "ize"), ("abli", "able"),
        ("alli", "al"), ("entli", "ent"), ("eli", "e"),
        ("ousli", "ous"), ("ization", "ize"), ("ation", "ate"),
        ("ator", "ate"), ("alism", "al"), ("iveness", "ive"),
        ("fulness", "ful"), ("ousness", "ous"), ("aliti", "al"),
        ("iviti", "ive"), ("biliti", "ble"),
    ]
    for suffix, replacement in step2_map:
        if word.endswith(suffix):
            stem = word[:-len(suffix)]
            if _measure(stem) > 0:
                word = stem + replacement
            break

    step3_map = [
        ("icate", "ic"), ("ative", ""), ("alize", "al"),
        ("iciti", "ic"), ("ical", "ic"), ("ful", ""), ("ness", ""),
    ]
    for suffix, replacement in step3_map:
        if word.endswith(suffix):
            stem = word[:-len(suffix)]
            if _measure(stem) > 0:
                word = stem + replacement
            break

    step4_suffixes = [
        "al", "ance", "ence", "er", "ic", "able", "ible", "ant",
        "ement", "ment", "ent", "ion", "ou", "ism", "ate", "iti",
        "ous", "ive", "ize",
    ]
    for suffix in sorted(step4_suffixes, key=len, reverse=True):
        if word.endswith(suffix):
            stem = word[:-len(suffix)]
            if _measure(stem) > 1:
                if suffix == "ion":
                    if stem and stem[-1] in ("s", "t"):
                        word = stem
                else:
                    word = stem
            break

    if word.endswith("e"):
        stem = word[:-1]
        m = _measure(stem)
        if m > 1 or (m == 1 and not _ends_cvc(stem)):
            word = stem

    if _measure(word) > 1 and _ends_double_consonant(word) and word.endswith("l"):
        word = word[:-1]

    return word


# =====================================================================
# Alias generation (improved)
# =====================================================================

TITLES = frozenset([
    "dr.", "dr", "mr.", "mr", "mrs.", "mrs", "ms.", "ms",
    "president", "saint", "st.", "st", "sir", "lord", "lady",
    "prof.", "prof", "professor", "reverend", "rev.", "rev",
    "captain", "capt.", "general", "gen.", "admiral", "adm.",
    "senator", "sen.", "governor", "gov.", "representative", "rep.",
    "judge", "chancellor", "ambassador", "amb.",
])

SUFFIXES = [
    ", jr.", ", jr", ", sr.", ", sr", ", iii", ", ii", ", iv",
    ", ph.d.", ", phd", ", md", ", esq.", ", esq",
    ", j.d.", ", m.d.", ", ph.d", ", d.d.s.",
]

MINOR_WORDS = frozenset([
    "the", "a", "an", "of", "in", "on", "at", "for", "and",
    "to", "with", "by", "from", "de", "la", "le", "del", "van", "von",
])

# Special programming-language aliases
PROGRAMMING_LANG_ALIASES = {
    "c++": "cplusplus",
    "c#": "csharp",
    "f#": "fsharp",
    "r#": "rsharp",
    "objective-c": "objectivec",
}


def _ascii_fold(text: str) -> str:
    """NFKD + ASCII ignore → strips diacritics."""
    s = unicodedata.normalize('NFKD', text)
    return s.encode('ascii', 'ignore').decode('ascii')


def generate_aliases(lemma: str) -> List[str]:
    """
    Generate all plausible alias variants for a given lemma.

    Returns a list of unique alias strings (lowercased, stripped).
    Each alias is at least 2 characters long.
    """
    text = _ascii_fold(lemma).lower().strip()
    if not text or len(text) < 2:
        return []

    aliases = set()
    aliases.add(text)  # Always include the original

    # Special programming-language aliases
    if text in PROGRAMMING_LANG_ALIASES:
        aliases.add(PROGRAMMING_LANG_ALIASES[text])

    # 1. Handle "The" prefix
    if text.startswith("the "):
        aliases.add(text[4:])

    # 2. Handle commas (inverted names)
    if "," in text:
        parts = text.split(",", 1)
        aliases.add(f"{parts[1].strip()} {parts[0].strip()}")

    # 3. Handle periods in abbreviations
    if "." in text:
        no_periods = text.replace(".", "")
        aliases.add(no_periods)
        no_spaces = no_periods.replace(" ", "")
        if len(no_spaces) >= 2:
            aliases.add(no_spaces)

    # 4. Handle common titles (prefix and suffix)
    words = text.split()
    for title in TITLES:
        if text.startswith(title + " "):
            without_title = text[len(title) + 1:]
            if len(without_title) >= 2:
                aliases.add(without_title)
        if text.endswith(", " + title):
            without_suffix = text[:-(len(title) + 2)]
            if len(without_suffix) >= 2:
                aliases.add(without_suffix)

    # 5. Handle suffixes: Jr., Sr., III, etc.
    for suffix in SUFFIXES:
        if text.endswith(suffix):
            without_suffix = text[:-len(suffix)]
            if len(without_suffix) >= 2:
                aliases.add(without_suffix)

    # 6. Generate acronym from first letters
    significant_words = [w for w in words if w not in MINOR_WORDS]
    if len(significant_words) >= 2:
        acronym = "".join(w[0] for w in significant_words if w[0].isalpha())
        if len(acronym) >= 2:
            aliases.add(acronym)

    # 7. Expand single-letter initials
    if len(words) >= 3:
        for i, w in enumerate(words):
            if len(w) == 1 and w.isalpha():
                break
        else:
            abbr = []
            for w in words:
                if w not in MINOR_WORDS:
                    abbr.append(w[0] if w else "")
            if len(abbr) >= 2:
                abbreviated = " ".join(abbr)
                if abbreviated != text and len(abbreviated) >= 2:
                    aliases.add(abbreviated)

    # 8. Handle apostrophes: "O'Brien" → "obrien"
    if "'" in text:
        aliases.add(text.replace("'", ""))

    # 9. Handle hyphens: "long-term" → "longterm", "long term"
    if "-" in text:
        aliases.add(text.replace("-", ""))
        aliases.add(text.replace("-", " "))

    # 10. Pure alphanumeric stripped form (handles C++, 3D, .NET)
    stripped = re.sub(r"[^a-z0-9]+", "", text)
    if len(stripped) >= 2 and stripped != text:
        aliases.add(stripped)

    # Filter: minimum 2 chars, strip whitespace
    return [a.strip() for a in aliases if len(a.strip()) >= 2]


def tokenize_lemma(lemma: str) -> List[str]:
    """Split lemma into lowercase word fragments, minimum 2 chars."""
    if not lemma:
        return []
    # ascii-fold BEFORE splitting (fix 2026-09-08): "Napoléon" used to split
    # on the é into "napol"+"on", breaking bigram adjacency and recall for
    # every accented word.  NFKD + ascii-ignore -> "napoleon".  NOTE: takes
    # effect on the NEXT fragment-table rebuild (TODO row 43).
    text = _ascii_fold(lemma.lower().strip())
    text = text.replace("-", " ")
    words = re.split(r'[^a-z0-9\']+', text)
    return [w.strip("'") for w in words if w.strip("'") and len(w.strip("'")) >= 2]


# =====================================================================
# Database schema (5 tables)
# =====================================================================

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS lemma_fragment (
    fragment TEXT NOT NULL,
    entry_id INTEGER NOT NULL,
    position INTEGER NOT NULL DEFAULT 0,
    PRIMARY KEY (fragment, entry_id)
);

CREATE TABLE IF NOT EXISTS lemma_fragment_stemmed (
    stem TEXT NOT NULL,
    entry_id INTEGER NOT NULL,
    original_fragment TEXT NOT NULL,
    position INTEGER NOT NULL DEFAULT 0,
    PRIMARY KEY (stem, entry_id)
);

CREATE TABLE IF NOT EXISTS lemma_alias (
    alias TEXT NOT NULL,
    entry_id INTEGER NOT NULL,
    alias_type TEXT DEFAULT 'rule',
    PRIMARY KEY (alias, entry_id)
);

CREATE TABLE IF NOT EXISTS gloss_fragment (
    fragment TEXT NOT NULL,
    entry_id INTEGER NOT NULL,
    position INTEGER NOT NULL DEFAULT 0,
    PRIMARY KEY (fragment, entry_id)
);

CREATE TABLE IF NOT EXISTS microgloss_fragment (
    fragment TEXT NOT NULL,
    entry_id INTEGER NOT NULL,
    position INTEGER NOT NULL DEFAULT 0,
    PRIMARY KEY (fragment, entry_id)
);

CREATE INDEX IF NOT EXISTS idx_lemma_fragment ON lemma_fragment(fragment);
CREATE INDEX IF NOT EXISTS idx_lemma_fragment_stemmed ON lemma_fragment_stemmed(stem);
CREATE INDEX IF NOT EXISTS idx_lemma_alias ON lemma_alias(alias);
CREATE INDEX IF NOT EXISTS idx_gloss_fragment ON gloss_fragment(fragment);
CREATE INDEX IF NOT EXISTS idx_microgloss_fragment ON microgloss_fragment(fragment);
"""


def get_connection(db_path: str) -> sqlite3.Connection:
    conn = sqlite3.connect(db_path, timeout=60)
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA busy_timeout=30000")
    return conn


# =====================================================================
# Core indexing functions
# =====================================================================

def _parse_synonyms(synonyms_json: str, max_synonyms: int) -> List[str]:
    """Parse a JSON array of synonyms; return capped list of clean strings."""
    if not synonyms_json:
        return []
    try:
        data = json.loads(synonyms_json)
        if not isinstance(data, list):
            return []
        out = []
        for item in data:
            if isinstance(item, str):
                s = item.strip().lower()
                if s and len(s) >= 2 and s not in out:
                    out.append(s)
            elif isinstance(item, dict):
                s = str(item.get('synonym', '')).strip().lower()
                if s and len(s) >= 2 and s not in out:
                    out.append(s)
            if len(out) >= max_synonyms:
                break
        return out
    except (json.JSONDecodeError, TypeError):
        return []


def index_entries(conn: sqlite3.Connection, entry_ids: List[int],
                  include_synonyms: bool = True, max_synonyms: int = 10,
                  include_gloss: bool = True) -> Dict[str, int]:
    """
    Index specific entries into ALL five fragment/alias tables.

    Args:
        conn: Open SQLite connection to synapedia.db
        entry_ids: List of entry IDs to index
        include_synonyms: If True, read synonyms_json and add as aliases
        max_synonyms: Max synonyms per entry to add
        include_gloss: If True, also index gloss and microgloss texts

    Returns:
        Dict with counts: {"fragments", "stems", "aliases", "gloss", "microgloss"}
    """
    cur = conn.cursor()
    counts = {"fragments": 0, "stems": 0, "aliases": 0, "gloss": 0, "microgloss": 0}

    if not entry_ids:
        return counts

    placeholders = ",".join("?" * len(entry_ids))
    if include_synonyms and include_gloss:
        cur.execute(f"""
            SELECT entry_id, lemma, synonyms_json, gloss, microgloss
            FROM synapedia_entry
            WHERE entry_id IN ({placeholders})
        """, entry_ids)
    elif include_synonyms:
        cur.execute(f"""
            SELECT entry_id, lemma, synonyms_json, NULL, NULL
            FROM synapedia_entry
            WHERE entry_id IN ({placeholders})
        """, entry_ids)
    else:
        cur.execute(f"""
            SELECT entry_id, lemma, NULL, NULL, NULL
            FROM synapedia_entry
            WHERE entry_id IN ({placeholders})
        """, entry_ids)

    rows = cur.fetchall()
    if not rows:
        return counts

    fragment_rows = []
    stem_rows = []
    alias_rows = []
    gloss_rows = []
    microgloss_rows = []

    for row in rows:
        entry_id = row[0]
        lemma = row[1]
        synonyms_json = row[2]
        gloss = row[3] if len(row) > 3 else None
        microgloss = row[4] if len(row) > 4 else None

        # --- Lemma fragments (always) ---
        if lemma:
            words = tokenize_lemma(lemma)
            for pos, word in enumerate(words):
                fragment_rows.append((word, entry_id, pos))
                stem = porter_stem(word)
                stem_rows.append((stem, entry_id, word, pos))

        # --- Aliases (if enabled) ---
        if lemma:
            for alias in generate_aliases(lemma):
                alias_rows.append((alias, entry_id, "rule"))

        if include_synonyms and synonyms_json:
            for syn in _parse_synonyms(synonyms_json, max_synonyms):
                alias_rows.append((syn, entry_id, "synonym"))

        # --- Gloss fragments (if enabled) ---
        if include_gloss and gloss:
            gloss_tokens = tokenize_lemma(gloss)
            for pos, word in enumerate(gloss_tokens):
                gloss_rows.append((word, entry_id, pos))

        # --- Microgloss fragments (if enabled) ---
        if include_gloss and microgloss:
            micro_tokens = tokenize_lemma(microgloss)
            for pos, word in enumerate(micro_tokens):
                microgloss_rows.append((word, entry_id, pos))

    # Batch inserts
    if fragment_rows:
        cur.executemany("""
            INSERT OR IGNORE INTO lemma_fragment (fragment, entry_id, position)
            VALUES (?, ?, ?)
        """, fragment_rows)
        counts["fragments"] = cur.rowcount

    if stem_rows:
        cur.executemany("""
            INSERT OR IGNORE INTO lemma_fragment_stemmed (stem, entry_id, original_fragment, position)
            VALUES (?, ?, ?, ?)
        """, stem_rows)
        counts["stems"] = cur.rowcount

    if alias_rows:
        cur.executemany("""
            INSERT OR IGNORE INTO lemma_alias (alias, entry_id, alias_type)
            VALUES (?, ?, ?)
        """, alias_rows)
        counts["aliases"] = cur.rowcount

    if gloss_rows:
        cur.executemany("""
            INSERT OR IGNORE INTO gloss_fragment (fragment, entry_id, position)
            VALUES (?, ?, ?)
        """, gloss_rows)
        counts["gloss"] = cur.rowcount

    if microgloss_rows:
        cur.executemany("""
            INSERT OR IGNORE INTO microgloss_fragment (fragment, entry_id, position)
            VALUES (?, ?, ?)
        """, microgloss_rows)
        counts["microgloss"] = cur.rowcount

    conn.commit()
    return counts


def remove_entries(conn: sqlite3.Connection, entry_ids: List[int]) -> None:
    if not entry_ids:
        return
    cur = conn.cursor()
    placeholders = ",".join("?" * len(entry_ids))
    cur.execute(f"DELETE FROM lemma_fragment WHERE entry_id IN ({placeholders})", entry_ids)
    cur.execute(f"DELETE FROM lemma_fragment_stemmed WHERE entry_id IN ({placeholders})", entry_ids)
    cur.execute(f"DELETE FROM lemma_alias WHERE entry_id IN ({placeholders})", entry_ids)
    cur.execute(f"DELETE FROM gloss_fragment WHERE entry_id IN ({placeholders})", entry_ids)
    cur.execute(f"DELETE FROM microgloss_fragment WHERE entry_id IN ({placeholders})", entry_ids)
    conn.commit()


# =====================================================================
# Full rebuild
# =====================================================================

def full_rebuild(conn: sqlite3.Connection, batch_size: int = 5000,
                 include_synonyms: bool = True, max_synonyms: int = 10,
                 include_gloss: bool = True) -> Dict[str, int]:
    cur = conn.cursor()
    conn.executescript(SCHEMA_SQL)
    conn.commit()

    # --- Lemma phase ---
    cur.execute("SELECT COUNT(*) FROM synapedia_entry WHERE lemma IS NOT NULL AND lemma != ''")
    total_lemma = cur.fetchone()[0]
    print(f"Total entries with lemmas to index: {total_lemma:,}")

    if total_lemma == 0:
        return {"fragments": 0, "stems": 0, "aliases": 0, "gloss": 0, "microgloss": 0}

    t0 = time.time()
    offset = 0
    total_counts = {"fragments": 0, "stems": 0, "aliases": 0, "gloss": 0, "microgloss": 0}

    while offset < total_lemma:
        cur.execute("""
            SELECT entry_id, lemma FROM synapedia_entry
            WHERE lemma IS NOT NULL AND lemma != ''
            ORDER BY entry_id
            LIMIT ? OFFSET ?
        """, (batch_size, offset))

        rows = cur.fetchall()
        if not rows:
            break

        entry_ids = [r[0] for r in rows]
        counts = index_entries(conn, entry_ids,
                               include_synonyms=include_synonyms,
                               max_synonyms=max_synonyms,
                               include_gloss=include_gloss)

        for k, v in counts.items():
            total_counts[k] += v

        offset += batch_size
        elapsed = time.time() - t0
        rate = offset / elapsed if elapsed > 0 else 0
        print(f"  Lemma phase: {offset:,}/{total_lemma:,} entries | "
              f"frag={total_counts['fragments']:,} stems={total_counts['stems']:,} "
              f"aliases={total_counts['aliases']:,} "
              f"gloss={total_counts['gloss']:,} micro={total_counts['microgloss']:,} | "
              f"{rate:,.0f} entries/s", end="\r")

    elapsed = time.time() - t0
    lemma_rate = total_lemma / elapsed if elapsed else 0
    print(f"\n  Lemma phase done in {elapsed:.1f}s ({lemma_rate:,.0f} entries/s)")

    # --- Gloss phase for entries WITHOUT lemmas (e.g., Wikipedia articles with only gloss) ---
    if include_gloss:
        cur.execute("""
            SELECT COUNT(*) FROM synapedia_entry
            WHERE (gloss IS NOT NULL AND gloss != '')
              AND (lemma IS NULL OR lemma = '')
        """)
        total_gloss_only = cur.fetchone()[0]
        if total_gloss_only > 0:
            print(f"  Gloss-only phase: {total_gloss_only:,} entries")
            offset = 0
            while offset < total_gloss_only:
                cur.execute("""
                    SELECT entry_id, NULL, NULL, gloss, microgloss FROM synapedia_entry
                    WHERE (gloss IS NOT NULL AND gloss != '')
                      AND (lemma IS NULL OR lemma = '')
                    ORDER BY entry_id
                    LIMIT ? OFFSET ?
                """, (batch_size, offset))
                rows = cur.fetchall()
                if not rows:
                    break
                entry_ids = [r[0] for r in rows]
                # We need to call index_entries with a special mode: only gloss/micro.
                # Since these entries have no lemma, index_entries will produce no lemma frags.
                # But we need gloss frags. So we'll directly insert gloss rows.
                gloss_rows = []
                micro_rows = []
                for row in rows:
                    eid = row[0]
                    gloss = row[3] if len(row) > 3 else None
                    micro = row[4] if len(row) > 4 else None
                    if gloss:
                        tokens = tokenize_lemma(gloss)
                        for pos, w in enumerate(tokens):
                            gloss_rows.append((w, eid, pos))
                    if micro:
                        tokens = tokenize_lemma(micro)
                        for pos, w in enumerate(tokens):
                            micro_rows.append((w, eid, pos))
                if gloss_rows:
                    cur.executemany("INSERT OR IGNORE INTO gloss_fragment (fragment, entry_id, position) VALUES (?,?,?)", gloss_rows)
                    total_counts['gloss'] += cur.rowcount
                if micro_rows:
                    cur.executemany("INSERT OR IGNORE INTO microgloss_fragment (fragment, entry_id, position) VALUES (?,?,?)", micro_rows)
                    total_counts['microgloss'] += cur.rowcount
                conn.commit()
                offset += batch_size
                print(f"    Gloss-only: {offset:,}/{total_gloss_only:,}", end="\r")
            print()

    elapsed_total = time.time() - t0
    print(f"  Full rebuild done in {elapsed_total:.1f}s")
    return total_counts


# =====================================================================
# Stats
# =====================================================================

def print_stats(conn: sqlite3.Connection) -> None:
    cur = conn.cursor()

    print("\n=== Index Table Statistics ===\n")

    tables = ["lemma_fragment", "lemma_fragment_stemmed", "lemma_alias",
              "gloss_fragment", "microgloss_fragment"]
    for table in tables:
        cur.execute(f"SELECT COUNT(*) FROM {table}")
        count = cur.fetchone()[0]
        cur.execute(f"SELECT COUNT(DISTINCT entry_id) FROM {table}")
        entries = cur.fetchone()[0]
        print(f"  {table}: {count:,} rows, {entries:,} unique entries")

    cur.execute("SELECT COUNT(*) FROM synapedia_entry WHERE lemma IS NOT NULL AND lemma != ''")
    total_entries = cur.fetchone()[0]
    cur.execute("SELECT COUNT(*) FROM synapedia_entry WHERE (gloss IS NOT NULL AND gloss != '')")
    total_gloss = cur.fetchone()[0]
    cur.execute("SELECT COUNT(*) FROM synapedia_entry WHERE (microgloss IS NOT NULL AND microgloss != '')")
    total_micro = cur.fetchone()[0]

    cur.execute("SELECT COUNT(DISTINCT entry_id) FROM lemma_fragment")
    frag_entries = cur.fetchone()[0]
    cur.execute("SELECT COUNT(DISTINCT entry_id) FROM lemma_alias")
    alias_entries = cur.fetchone()[0]
    cur.execute("SELECT COUNT(DISTINCT entry_id) FROM gloss_fragment")
    gloss_entries = cur.fetchone()[0]
    cur.execute("SELECT COUNT(DISTINCT entry_id) FROM microgloss_fragment")
    micro_entries = cur.fetchone()[0]

    print(f"\n  Total entries with lemmas: {total_entries:,}")
    print(f"  Total entries with gloss:  {total_gloss:,}")
    print(f"  Total entries with micro:  {total_micro:,}")
    print(f"  Entries with lemma frags:  {frag_entries:,} ({frag_entries/total_entries*100:.1f}%)")
    print(f"  Entries with aliases:      {alias_entries:,} ({alias_entries/total_entries*100:.1f}%)")
    print(f"  Entries with gloss frags:  {gloss_entries:,} ({gloss_entries/total_entries*100:.1f}%)")
    print(f"  Entries with micro frags:  {micro_entries:,} ({micro_entries/total_entries*100:.1f}%)")

    try:
        cur.execute("SELECT alias_type, COUNT(*) FROM lemma_alias GROUP BY alias_type")
        print("\n  Alias types:")
        for atype, cnt in cur.fetchall():
            print(f"    {atype:<12} {cnt:>12,}")
    except sqlite3.OperationalError:
        pass

    print("\n  Most common fragments (lemma):")
    cur.execute("""
        SELECT fragment, COUNT(DISTINCT entry_id) as cnt
        FROM lemma_fragment
        GROUP BY fragment
        ORDER BY cnt DESC
        LIMIT 10
    """)
    for row in cur.fetchall():
        print(f"    {row[0]:25s}: {row[1]:>8,} entries")

    print("\n  Most common fragments (gloss):")
    cur.execute("""
        SELECT fragment, COUNT(DISTINCT entry_id) as cnt
        FROM gloss_fragment
        GROUP BY fragment
        ORDER BY cnt DESC
        LIMIT 10
    """)
    for row in cur.fetchall():
        print(f"    {row[0]:25s}: {row[1]:>8,} entries")

    print("\n  Most common aliases:")
    cur.execute("""
        SELECT alias, COUNT(DISTINCT entry_id) as cnt
        FROM lemma_alias
        GROUP BY alias
        ORDER BY cnt DESC
        LIMIT 10
    """)
    for row in cur.fetchall():
        print(f"    {row[0]:25s}: {row[1]:>8,} entries")

    print("\n  Sample aliases that differ from lemma:")
    cur.execute("""
        SELECT a.alias, e.lemma
        FROM lemma_alias a
        JOIN synapedia_entry e ON e.entry_id = a.entry_id
        WHERE a.alias != LOWER(TRIM(e.lemma))
          AND a.alias NOT LIKE '% %'
          AND LENGTH(a.alias) >= 3
        LIMIT 20
    """)
    for row in cur.fetchall():
        print(f"    {row[0]:25s} ← {row[1]}")


# =====================================================================
# Self-test / virtual simulation
# =====================================================================

def run_self_test() -> None:
    """
    Build a tiny in-memory index and run queries to demonstrate behavior
    on happy paths and edge cases.
    """
    print("=== SELF TEST / VIRTUAL SIMULATION (with gloss) ===")
    conn = sqlite3.connect(":memory:")
    conn.executescript(SCHEMA_SQL)
    cur = conn.cursor()

    cur.execute("""
        CREATE TABLE synapedia_entry (
            entry_id INTEGER PRIMARY KEY,
            lemma TEXT,
            gloss TEXT,
            microgloss TEXT,
            synonyms_json TEXT
        )
    """)

    test_entries = [
        (1, "bank", "financial institution that accepts deposits and provides loans",
         "financial institution that accepts deposits", '["financial institution", "river bank"]'),
        (2, "screwdriver", "hand tool for driving screws into wood or metal",
         "hand tool for driving screws", '["torque driver"]'),
        (3, "Mount Everest", "the highest mountain on Earth, located in the Himalayas",
         "highest mountain on Earth", '["Everest"]'),
        (4, "surgical knife", "a knife used in surgery for making incisions",
         "knife used in surgery", '["scalpel"]'),
        (5, "hobby knife", "small knife for model making and crafts",
         "small knife for crafts", '[]'),
    ]
    cur.executemany("INSERT INTO synapedia_entry (entry_id, lemma, gloss, microgloss, synonyms_json) "
                    "VALUES (?, ?, ?, ?, ?)", test_entries)
    conn.commit()

    ids = [e[0] for e in test_entries]
    counts = index_entries(conn, ids, include_synonyms=True, max_synonyms=10, include_gloss=True)
    print(f"Indexed: {counts}")

    def fragment_hit(table, query):
        tokens = query.lower().split()
        if not tokens:
            return []
        rarest = None
        best = 10**9
        for t in tokens:
            cur.execute(f"SELECT COUNT(DISTINCT entry_id) FROM {table} WHERE fragment=?", (t,))
            cnt = cur.fetchone()[0]
            if cnt > 0 and cnt < best:
                best = cnt
                rarest = t
        if rarest is None:
            return []
        cur.execute(f"SELECT entry_id FROM {table} WHERE fragment=?", (rarest,))
        ids = [r[0] for r in cur.fetchall()]
        for t in tokens:
            if t != rarest:
                cur.execute(f"SELECT entry_id FROM {table} WHERE fragment=?", (t,))
                tok_ids = {r[0] for r in cur.fetchall()}
                ids = [i for i in ids if i in tok_ids]
                if not ids:
                    break
        return sorted(ids)

    def lookup_lemma(lemma):
        cur.execute("SELECT entry_id, lemma FROM synapedia_entry WHERE lemma = ?", (lemma,))
        return [r[0] for r in cur.fetchall()]

    queries = [
        ("gloss:hand tool", "gloss_fragment"),
        ("gloss:financial institution", "gloss_fragment"),
        ("gloss:highest mountain", "gloss_fragment"),
        ("lemma:bank", "lemma_fragment"),
        ("micro:surgery", "microgloss_fragment"),
        ("gloss:screw", "gloss_fragment"),
    ]

    print(f"\n{'Query':<35} {'Table':<20} {'Hits':<20}")
    print("-" * 75)
    for query, table in queries:
        if query.startswith("lemma:"):
            q = query.split(":", 1)[1]
            hits = lookup_lemma(q)
        else:
            q = query.split(":", 1)[1]
            hits = fragment_hit(table, q)
        print(f"{query:<35} {table:<20} {str(hits):<20}")

    # Show that "hand tool" now finds screwdriver via gloss
    print("\n  Key test: 'hand tool' → should find 'screwdriver' via gloss_fragment")
    hits = fragment_hit("gloss_fragment", "hand tool")
    print(f"    gloss_fragment('hand tool') = {hits}")
    # Also show that "financial institution" now finds bank via microgloss
    print("  Key test: 'financial institution' → should find 'bank' via microgloss_fragment")
    hits = fragment_hit("microgloss_fragment", "financial institution")
    print(f"    microgloss_fragment('financial institution') = {hits}")

    conn.close()
    print("\nSelf-test complete.\n")


# =====================================================================
# CLI
# =====================================================================

def main():
    parser = argparse.ArgumentParser(
        description="Build fragment, alias, and gloss index tables for Synapedia Search v3"
    )
    parser.add_argument("--db", default="synapedia.db", help="Path to synapedia.db")
    parser.add_argument("--entry-ids", help="Comma-separated list of entry IDs to index incrementally")
    parser.add_argument("--remove-ids", help="Comma-separated list of entry IDs to remove from index")
    parser.add_argument("--stats", action="store_true", help="Print coverage statistics")
    parser.add_argument("--batch", type=int, default=5000, help="Batch size for full rebuild")
    parser.add_argument("--include-synonyms", dest="include_synonyms", action="store_true",
                        default=True,
                        help="Include synonym aliases (default: True)")
    parser.add_argument("--no-synonyms", dest="include_synonyms", action="store_false",
                        help="Disable synonym aliases for a faster rebuild")
    parser.add_argument("--include-gloss", dest="include_gloss", action="store_true",
                        default=True,
                        help="Include gloss and microgloss fragments (default: True)")
    parser.add_argument("--no-gloss", dest="include_gloss", action="store_false",
                        help="Disable gloss/microgloss fragment indexing")
    parser.add_argument("--max-synonyms", type=int, default=10,
                        help="Max synonyms per entry (default: 10)")
    parser.add_argument("--self-test", action="store_true",
                        help="Run virtual simulation on an in-memory corpus and exit")
    args = parser.parse_args()

    if args.self_test:
        run_self_test()
        return 0

    db_path = Path(args.db).resolve()
    if not db_path.exists():
        print(f"ERROR: Database not found: {db_path}", file=sys.stderr)
        return 1

    conn = get_connection(str(db_path))
    t0 = time.time()

    if args.stats:
        print_stats(conn)
        conn.close()
        return 0

    if args.remove_ids:
        entry_ids = [int(x.strip()) for x in args.remove_ids.split(",") if x.strip()]
        remove_entries(conn, entry_ids)
        print(f"Removed {len(entry_ids)} entries from index tables")
        conn.close()
        return 0

    if args.entry_ids:
        entry_ids = [int(x.strip()) for x in args.entry_ids.split(",") if x.strip()]
        counts = index_entries(conn, entry_ids,
                               include_synonyms=args.include_synonyms,
                               max_synonyms=args.max_synonyms,
                               include_gloss=args.include_gloss)
        elapsed = time.time() - t0
        print(f"\nIncremental update for {len(entry_ids)} entries:")
        print(f"  Lemma fragments: {counts['fragments']:,}")
        print(f"  Lemma stems:     {counts['stems']:,}")
        print(f"  Aliases:         {counts['aliases']:,}")
        print(f"  Gloss fragments: {counts['gloss']:,}")
        print(f"  Micro fragments: {counts['microgloss']:,}")
        print(f"  Time:            {elapsed:.2f}s")
        # Note: for incremental, we don't clear the old tables; we just add new rows.
        # If you need a full re-index, do a full rebuild.
        conn.close()
        return 0

    # Full rebuild
    print(f"Building fragment/alias/gloss index for {db_path}")
    print(f"  Tables: lemma_fragment, lemma_fragment_stemmed, lemma_alias, "
          f"gloss_fragment, microgloss_fragment")
    print(f"  Synonyms:  {'enabled' if args.include_synonyms else 'disabled'}")
    print(f"  Gloss:     {'enabled' if args.include_gloss else 'disabled'}")
    print()

    conn.executescript(SCHEMA_SQL)
    conn.commit()

    print("Clearing existing index data...")
    for table in ["lemma_fragment", "lemma_fragment_stemmed", "lemma_alias",
                  "gloss_fragment", "microgloss_fragment"]:
        cur = conn.cursor()
        cur.execute(f"SELECT COUNT(*) FROM {table}")
        count = cur.fetchone()[0]
        cur.execute(f"DELETE FROM {table}")
        print(f"  {table}: {count:,} rows cleared")

    total_counts = full_rebuild(conn, args.batch,
                                include_synonyms=args.include_synonyms,
                                max_synonyms=args.max_synonyms,
                                include_gloss=args.include_gloss)

    print(f"\n=== Rebuild Complete ===")
    print(f"  Total lemma fragments: {total_counts['fragments']:,}")
    print(f"  Total lemma stems:     {total_counts['stems']:,}")
    print(f"  Total aliases:         {total_counts['aliases']:,}")
    print(f"  Total gloss fragments: {total_counts['gloss']:,}")
    print(f"  Total micro fragments: {total_counts['microgloss']:,}")

    cur = conn.cursor()
    cur.execute("SELECT alias_type, COUNT(*) FROM lemma_alias GROUP BY alias_type")
    for atype, cnt in cur.fetchall():
        print(f"    {atype:<12} {cnt:>12,}")

    print_stats(conn)
    conn.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())