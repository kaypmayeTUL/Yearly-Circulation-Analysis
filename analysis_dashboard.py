"""
Collection Trend Analysis
=========================

One file, two ways to run it:

    streamlit run analysis_dashboard.py          # interactive dashboard
    python analysis_dashboard.py -i usage.csv    # batch run: CSVs + PNGs to ./outputs

Reads a physical-circulation export (one row per Title x Loan Fiscal Year)
and analyzes LC classes and subclasses, full subject headings, subject
heading components (head term, topical, geographic, chronological, form),
geographic mentions, usage-decay weeding candidates, e-book candidates, and
subject retention criteria (add --retention on the command line).
Works with whatever fiscal years are in the data; pick one year in the
dashboard for a single-year snapshot with year-over-year context.

Input columns:
  Title, Author, Publication Year, Call Number, Subjects,
  Loan Fiscal Year, Loans (In House + Not In House)
Optional holdings CSV: Call Number plus Title or Title (Normalized).

Sections of this file:
  1. Analysis engine   - parsing, name-variant merging, trend math, CLI runs
  2. Dashboard helpers - cached computations and charts
  3. Dashboard UI      - run_dashboard()
  4. Decision guide    - text shown in the Guide tab
  5. Entry point       - dashboard under Streamlit, command line otherwise
"""

from __future__ import annotations

import argparse
import io
import os
import re
import string
import sys
import unicodedata
from collections import Counter, defaultdict, namedtuple
from functools import lru_cache
from typing import Optional

import matplotlib
matplotlib.use("Agg")   # PNGs are written to disk, never shown on screen
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

# Outside `streamlit run` the @st.cache_data decorators still work (plain
# in-memory cache) but warn once per function; keep command-line runs quiet.
import logging
logging.getLogger("streamlit.runtime.caching.cache_data_api").setLevel(logging.ERROR)

CLI_DESCRIPTION = __doc__


# ===========================================================================
# 1. ANALYSIS ENGINE
# ===========================================================================

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

DEFAULT_INPUT = "physical_usage.csv"
DEFAULT_OUTDIR = "outputs"

# Fiscal-year columns are detected from the loaded data by configure_fy_window()
# and mutated in place. Downstream code reads FY_COLS at call time (not import
# time), so mutation is visible to importers who did `from ... import FY_COLS`.
# FIRST_FY / LAST_FY / FIRST_SHORT / LAST_SHORT are strings that get reassigned
# — anything that needs the current value must reference them through the
# module namespace (via `analysis_module.FIRST_FY`) or derive them from
# FY_COLS[0] / FY_COLS[-1] on the fly.
FY_COLS: list = []           # e.g. ["FY-2023", "FY-2024", "FY-2025", "FY-2026"]
FY_SHORT: list = []          # e.g. ["FY23", "FY24", "FY25", "FY26"]
FIRST_FY: str = ""
LAST_FY: str = ""
FIRST_SHORT: str = ""
LAST_SHORT: str = ""


def short_fy(fy_label) -> str:
    """Convert 'FY-2023' -> 'FY23'; fall back to the input if no match."""
    if fy_label is None:
        return ""
    m = re.match(r"^FY[-_ ]?(\d{4})$", str(fy_label).strip())
    if m:
        return f"FY{m.group(1)[-2:]}"
    return str(fy_label).replace(" ", "").replace("-", "").replace("_", "")


def detect_fy_window(df) -> list:
    """
    Read unique 'Loan Fiscal Year' values from the data and sort them
    chronologically by whatever 4-digit year appears in each label.
    """
    if "Loan Fiscal Year" not in df.columns:
        raise ValueError("Input must have a 'Loan Fiscal Year' column")
    unique = [
        str(v).strip() for v in df["Loan Fiscal Year"].dropna().unique()
        if str(v).strip()
    ]

    def _year_key(fy):
        m = re.search(r"(\d{4})", str(fy))
        return int(m.group(1)) if m else -1

    return sorted(set(unique), key=_year_key)


def configure_fy_window(df) -> list:
    """
    Detect the fiscal-year window from the data and populate module-level
    constants. Call once per data load. Returns the detected FY list.

    Requires at least 1 fiscal year. Callers that need trend fitting (weeding,
    e-book, subject/geographic shifts) should check `len(FY_COLS) >= 2`
    themselves — a single-year snapshot is a legitimate use case that this
    function does not need to block.
    """
    global FIRST_FY, LAST_FY, FIRST_SHORT, LAST_SHORT
    fy_cols = detect_fy_window(df)
    if len(fy_cols) < 1:
        raise ValueError(
            "No fiscal-year values detected in 'Loan Fiscal Year' column"
        )
    FY_COLS[:] = fy_cols                              # mutate in place
    FY_SHORT[:] = [short_fy(f) for f in fy_cols]      # mutate in place
    FIRST_FY = fy_cols[0]
    LAST_FY = fy_cols[-1]
    FIRST_SHORT = FY_SHORT[0]
    LAST_SHORT = FY_SHORT[-1]
    return fy_cols


def fy_window_slug() -> str:
    """Return e.g. 'fy23_fy26' for use in output file names."""
    if not FY_SHORT:
        return "fy_window"
    return f"{FY_SHORT[0].lower()}_{FY_SHORT[-1].lower()}"

# Chart styling
POS_COLOR = "#3E8E4F"   # green
NEG_COLOR = "#B84343"   # red
ZERO_COLOR = "#8A8A8A"  # gray for zero-change bars

# Discipline order (for consistent chart panel output)
DISCIPLINE_ORDER = ["Humanities", "Social & Behavioral Sciences", "Sciences", "Other/Unknown"]


# ---------------------------------------------------------------------------
# LC helpers
# ---------------------------------------------------------------------------

def get_class(call_num):
    """Single-letter LC Class (A, B, C, ...)."""
    if pd.isna(call_num):
        return None
    match = re.match(r"^([A-Z])", str(call_num).strip().upper())
    return match.group(1) if match else None


def get_subclass(call_num):
    """Full LC Subclass (B, BF, BR, KF, ...)."""
    if pd.isna(call_num):
        return None
    match = re.match(r"^([A-Z]{1,3})", str(call_num).strip().upper())
    return match.group(1) if match else None


def categorize_discipline(sub):
    """Group an LC subclass into a broad discipline bucket."""
    if sub is None or (isinstance(sub, float) and pd.isna(sub)) or not sub:
        return "Other/Unknown"
    if sub.startswith("TR"):
        return "Humanities"
    if sub.startswith("BF"):
        return "Sciences"
    first = sub[0]
    if first in {"Q", "R", "S", "T"}:
        return "Sciences"
    # U (Military Science) and V (Naval Science) sit with the social sciences:
    # defense, military policy and security studies are taught and collected
    # there, alongside the H and J material on the same topics.
    if first in {"G", "H", "J", "K", "L", "U", "V"}:
        return "Social & Behavioral Sciences"
    if first in {"C", "D", "E", "F", "M", "N", "P", "B"}:
        return "Humanities"
    return "Other/Unknown"


def normalize_title(title):
    """Lowercase, strip punctuation, collapse whitespace — for holdings/circulation joins."""
    if pd.isna(title):
        return ""
    t = str(title).lower().strip()
    t = t.translate(str.maketrans("", "", string.punctuation))
    return " ".join(t.split())


# Human-readable LC labels
LC_CLASS_DESC = {
    "A": "A - General Works",
    "B": "B - Philosophy, Psychology, Religion",
    "C": "C - Auxiliary Sciences of History",
    "D": "D - World History",
    "E": "E - History of the Americas (General)",
    "F": "F - History of the Americas (Local)",
    "G": "G - Geography, Anthropology, Recreation",
    "H": "H - Social Sciences",
    "J": "J - Political Science",
    "K": "K - Law",
    "L": "L - Education",
    "M": "M - Music",
    "N": "N - Fine Arts",
    "P": "P - Language and Literature",
    "Q": "Q - Science",
    "R": "R - Medicine",
    "S": "S - Agriculture",
    "T": "T - Technology",
    "U": "U - Military Science",
    "V": "V - Naval Science",
    "Z": "Z - Bibliography, Library Science",
}

LC_SUBCLASS_DESC = {
    "PS": "PS - American Literature", "NA": "NA - Architecture", "PR": "PR - English Literature",
    "PN": "PN - General Literature", "E": "E - History of America (General)", "N": "N - Visual Arts (General)",
    "PQ": "PQ - French, Italian, Spanish, Portuguese Literature", "DS": "DS - History of Asia",
    "PT": "PT - German Literature", "PA": "PA - Classical Philology", "ML": "ML - Literature of Music",
    "TR": "TR - Photography", "ND": "ND - Painting", "B": "B - Philosophy (General)",
    "F": "F - Local History of the Americas", "M": "M - Music (General)", "BL": "BL - Religions, Mythology",
    "DK": "DK - History of Russia/Soviet Union", "DA": "DA - History of Great Britain",
    "BH": "BH - Aesthetics", "BP": "BP - Islam, Bahaism, Theosophy", "CB": "CB - History of Civilization",
    "DF": "DF - History of Greece", "DG": "DG - History of Italy", "CC": "CC - Archaeology",
    "BR": "BR - Christianity", "BS": "BS - The Bible", "BX": "BX - Christian Denominations",
    "DP": "DP - History of Spain/Portugal", "PL": "PL - Languages/Literatures of Eastern Asia, Africa, Oceania",
    "BJ": "BJ - Ethics", "HQ": "HQ - Social Groups (Family, Marriage, Women)", "BF": "BF - Psychology",
    "HV": "HV - Social Pathology & Criminology", "HT": "HT - Communities, Classes, Races",
    "GN": "GN - Anthropology", "HD": "HD - Industries, Land & Labor", "JC": "JC - Political Theory",
    "HM": "HM - Sociology (General)", "LB": "LB - Theory & Practice of Education",
    "HC": "HC - Economic History & Conditions", "GE": "GE - Environmental Sciences",
    "H": "H - Social Sciences (General)", "K": "K - Law (General)", "KF": "KF - Law of the United States",
    "LC": "LC - Special Aspects of Education", "JK": "JK - Political Institutions (US)",
    "JZ": "JZ - International Relations", "HB": "HB - Economic Theory", "HF": "HF - Commerce",
    "GF": "GF - Human Ecology/Anthropogeography", "GV": "GV - Recreation, Leisure, Sports",
    "JS": "JS - Local Government", "QA": "QA - Mathematics", "QC": "QC - Physics",
    "QH": "QH - Natural History & Biology", "RC": "RC - Internal Medicine & Psychiatry",
    "Q": "Q - Science (General)", "QD": "QD - Chemistry", "QL": "QL - Zoology",
    "QP": "QP - Physiology", "SB": "SB - Plant Culture", "TX": "TX - Home Economics",
    "TK": "TK - Electrical Engineering, Electronics", "T": "T - Technology (General)",
    "S": "S - Agriculture (General)", "QK": "QK - Botany", "RA": "RA - Public Aspects of Medicine",
    "TA": "TA - Engineering (General)", "RT": "RT - Nursing", "SD": "SD - Forestry",
    "SF": "SF - Animal Culture", "R": "R - Medicine (General)", "QB": "QB - Astronomy",
    "QE": "QE - Geology", "GT": "GT - Manners and Customs (General)", "HN": "HN - Social History and Conditions",
    "D": "D - History (General)", "U": "U - Military Science", "TH": "TH - Building Construction",
    "PC": "PC - Romanic Philology/Languages", "DD": "DD - History of Germany",
    "PJ": "PJ - Oriental Philology/Literature", "PG": "PG - Slavic Philology/Languages",
}


# ---------------------------------------------------------------------------
# Place names: variant forms -> one canonical form
#
# The same place is written several ways across a catalog's history:
#   "New Orleans"          (legacy, unqualified head term)
#   "New Orleans (La.)"    (current LC form as a head term)
#   "Louisiana--New Orleans" (current LC form as a geographic subdivision)
#   "Portland (Oreg.)" vs "Portland (Or.)" (older vs. current qualifier)
#   "Sub-Saharan Africa" vs "Africa, Sub-Saharan" (variant vs. authorized)
# Counting those separately splits one real trend into two fake ones — one
# heading form "declining" while the other "rises" as records are recataloged.
# Everything below resolves them to one form before any loans are counted.
#
# Deliberately NOT merged, because the bare form is genuinely ambiguous or the
# names denote different entities in LCSH:
#   "New York" (state or city) · "Washington" (state or D.C.) · "Portland"
#   (Or. or Me.) · "Georgia" (state or country — treated as the state, as
#   before) · "Korea" vs "Korea (South)" · "Russia" vs "Soviet Union" ·
#   "Czech Republic" vs "Czechoslovakia" · "England" vs "Great Britain".
# Add local variants to _PLACE_ALIASES or _US_BARE_CITIES as they surface.
# ---------------------------------------------------------------------------

# US state -> current LC qualifier abbreviation (the canonical qualifier).
# State names match the LCSH forms used as geographic subdivisions, so
# "New York (State)" and "Washington (State)" keep their qualifiers.
_STATE_TO_QUALIFIER = {
    "Alabama": "Ala.", "Alaska": "Alaska", "Arizona": "Ariz.", "Arkansas": "Ark.",
    "California": "Calif.", "Colorado": "Colo.", "Connecticut": "Conn.",
    "Delaware": "Del.", "Florida": "Fla.", "Georgia": "Ga.", "Hawaii": "Hawaii",
    "Idaho": "Idaho", "Illinois": "Ill.", "Indiana": "Ind.", "Iowa": "Iowa",
    "Kansas": "Kan.", "Kentucky": "Ky.", "Louisiana": "La.", "Maine": "Me.",
    "Maryland": "Md.", "Massachusetts": "Mass.", "Michigan": "Mich.",
    "Minnesota": "Minn.", "Mississippi": "Miss.", "Missouri": "Mo.",
    "Montana": "Mont.", "Nebraska": "Neb.", "Nevada": "Nev.",
    "New Hampshire": "N.H.", "New Jersey": "N.J.", "New Mexico": "N.M.",
    "New York (State)": "N.Y.", "North Carolina": "N.C.", "North Dakota": "N.D.",
    "Ohio": "Ohio", "Oklahoma": "Okla.", "Oregon": "Or.", "Pennsylvania": "Pa.",
    "Rhode Island": "R.I.", "South Carolina": "S.C.", "South Dakota": "S.D.",
    "Tennessee": "Tenn.", "Texas": "Tex.", "Utah": "Utah", "Vermont": "Vt.",
    "Virginia": "Va.", "Washington (State)": "Wash.", "West Virginia": "W. Va.",
    "Wisconsin": "Wis.", "Wyoming": "Wyo.",
}

# Qualifier (current or legacy form) -> state name
_QUALIFIER_TO_STATE = {q: s for s, q in _STATE_TO_QUALIFIER.items()}
_QUALIFIER_TO_STATE.update({
    "N. Mex.": "New Mexico", "Oreg.": "Oregon", "Kans.": "Kansas", "Nebr.": "Nebraska",
})
_US_STATE_NAMES = frozenset(_STATE_TO_QUALIFIER)

# Unambiguous US cities that appear bare in legacy records -> state
_US_BARE_CITIES = {
    "New Orleans": "Louisiana", "Chicago": "Illinois", "Los Angeles": "California",
    "San Francisco": "California", "Boston": "Massachusetts",
    "Philadelphia": "Pennsylvania", "Atlanta": "Georgia", "Detroit": "Michigan",
    "Baltimore": "Maryland", "Seattle": "Washington (State)", "Miami": "Florida",
    "Houston": "Texas", "Dallas": "Texas", "Baton Rouge": "Louisiana",
}

# Variant name -> LCSH authorized form (applied to whole '--' parts only)
_PLACE_ALIASES = {
    "United States of America": "United States",
    "U.S": "United States",
    "United Kingdom": "Great Britain",
    "Sub-Saharan Africa": "Africa, Sub-Saharan",
    "Pacific Northwest": "Northwest, Pacific",
    "South (U.S.)": "Southern States",
    "Midwest": "Middle West",
    "Ivory Coast": "C\u00f4te d'Ivoire",
    "Washington, D.C": "Washington (D.C.)",
    "New York, N.Y": "New York (N.Y.)",
}

# Canonical place names recognized when they appear as a heading part.
# US cities and other places with a state qualifier ("Lafayette (La.)") are
# recognized from the qualifier itself and don't need to be listed.
_US_REGIONS = frozenset([
    "United States", "Southern States", "New England", "Middle West",
    "Northwest, Pacific", "Northeastern States", "Northwestern States",
    "Southeastern States", "Southwestern States", "Great Plains",
    "Mountain States", "Atlantic States", "Appalachian Region", "Gulf States",
    "Great Lakes", "West (U.S.)", "Washington (D.C.)", "New York (N.Y.)",
])
_EUROPE = frozenset([
    "France", "Germany", "Italy", "Spain", "Portugal", "Great Britain",
    "England", "Scotland", "Wales", "Ireland", "Netherlands", "Belgium",
    "Switzerland", "Austria", "Poland", "Russia", "Soviet Union", "Sweden",
    "Norway", "Denmark", "Finland", "Greece", "Turkey", "Hungary",
    "Czech Republic", "Czechoslovakia", "Romania", "Bulgaria", "Ukraine",
    "Serbia", "Croatia", "Slovenia", "Slovakia", "Iceland", "Estonia", "Latvia",
    "Lithuania", "Belarus", "Luxembourg", "Europe", "Western Europe",
    "Eastern Europe", "Central Europe", "Scandinavia", "Balkans",
    "Baltic States", "Mediterranean Region", "Iberian Peninsula",
])
_MIDEAST = frozenset([
    "Israel", "Palestine", "West Bank", "Gaza Strip", "Iran", "Iraq", "Syria",
    "Lebanon", "Jordan", "Saudi Arabia", "Yemen", "Egypt", "Kuwait", "Qatar",
    "Bahrain", "Oman", "United Arab Emirates", "Middle East",
    "Persian Gulf Region",
])
_ASIA = frozenset([
    "China", "Japan", "Korea", "Korea (South)", "Korea (North)", "India",
    "Pakistan", "Bangladesh", "Vietnam", "Thailand", "Indonesia", "Philippines",
    "Malaysia", "Singapore", "Afghanistan", "Nepal", "Sri Lanka", "Myanmar",
    "Cambodia", "Laos", "Mongolia", "Taiwan", "Asia", "East Asia",
    "Southeast Asia", "South Asia", "Central Asia", "Kazakhstan", "Uzbekistan",
])
_AFRICA = frozenset([
    "South Africa", "Nigeria", "Kenya", "Ethiopia", "Ghana", "Morocco",
    "Algeria", "Tunisia", "Libya", "Sudan", "Somalia", "Zimbabwe", "Uganda",
    "Tanzania", "Rwanda", "Mozambique", "Angola", "Cameroon", "Senegal", "Mali",
    "Namibia", "Botswana", "Zambia", "Malawi", "C\u00f4te d'Ivoire", "Africa",
    "Africa, Sub-Saharan", "West Africa", "East Africa", "North Africa",
    "Southern Africa",
])
_AMERICAS = frozenset([
    "Canada", "Mexico", "Brazil", "Argentina", "Chile", "Colombia", "Peru",
    "Venezuela", "Ecuador", "Bolivia", "Uruguay", "Paraguay", "Guatemala",
    "Honduras", "El Salvador", "Nicaragua", "Costa Rica", "Panama", "Cuba",
    "Dominican Republic", "Haiti", "Jamaica", "Puerto Rico", "North America",
    "South America", "Central America", "Latin America", "Caribbean Area",
    "West Indies",
])
_OCEANIA = frozenset(["Australia", "New Zealand", "Fiji", "Papua New Guinea", "Oceania"])

# Bare "New York" and "Washington" stay detectable (as before) but unmerged.
_KNOWN_GEOGRAPHIES = (
    _US_STATE_NAMES | _US_REGIONS | _EUROPE | _MIDEAST | _ASIA | _AFRICA
    | _AMERICAS | _OCEANIA | {"New York", "Washington"}
)

# "Name (Qualifier)" — the qualifier is the last parenthesized group
_QUALIFIED_PAT = re.compile(r"^(?P<name>.*\S)\s*\((?P<qual>[^()]+)\)$")

# (state, place) pairs that let a bare place in LC's subdivision form
# ("Ohio--Columbus") resolve to its qualified form ("Columbus (Ohio)").
# Seeded with the bare-city list; configure_name_index() adds every pair the
# loaded data proves by containing the qualified form somewhere, so a topical
# subdivision ("Louisiana--History") can never be mistaken for a place.
_SEED_PLACES_IN_STATE = frozenset(
    {(state, city) for city, state in _US_BARE_CITIES.items()}
    | {("New York (State)", "New York")}
)
_PLACES_IN_STATE = set(_SEED_PLACES_IN_STATE)

# Casefolded heading -> the spelling used for it everywhere (the form most
# common in the data). Only headings that occur in more than one
# capitalization are listed. Set by configure_name_index().
_HEADING_FORMS = {}

NameIndex = namedtuple("NameIndex", ["place_pairs", "heading_forms"])

_SPACE_BEFORE_PUNCT = re.compile(r"\s+([,;:.)\]])")
_SPACE_AFTER_OPEN = re.compile(r"([(\[])\s+")


@lru_cache(maxsize=None)
def _tidy_part(part):
    """Collapse whitespace, remove spaces before punctuation, drop edge punctuation."""
    p = " ".join(str(part).split())
    p = _SPACE_BEFORE_PUNCT.sub(r"\1", p)
    p = _SPACE_AFTER_OPEN.sub(r"\1", p)
    return p.strip(" .,;:")


@lru_cache(maxsize=None)
def _clean_part(part):
    """_tidy_part after Unicode normalization, so a precomposed "\u00e9" and
    "e" + combining accent are the same string."""
    return _tidy_part(unicodedata.normalize("NFC", str(part)))


def _split_parts(heading):
    """Split a heading into '--' parts, treating an em dash as the same delimiter."""
    return unicodedata.normalize("NFC", str(heading)).replace("\u2014", "--").split("--")


@lru_cache(maxsize=None)
def resolve_place(part):
    """
    Resolve one '--' part of a subject heading to a canonical place.

    Returns (place, parent_state, within_qualifier):
      place             canonical name, or None if the part isn't a place
      parent_state      US state the place sits in (None for states,
                        countries, and regions)
      within_qualifier  True for "Treme (New Orleans, La.)"-style parts, where
                        the qualifier names the city a smaller place sits in;
                        `place` is then that city.

    Examples:
      "New Orleans"             -> ("New Orleans (La.)", "Louisiana", False)
      "New Orleans (La.)"       -> ("New Orleans (La.)", "Louisiana", False)
      "Portland (Oreg.)"        -> ("Portland (Or.)", "Oregon", False)
      "Treme (New Orleans, La.)"-> ("New Orleans (La.)", "Louisiana", True)
      "Sub-Saharan Africa"      -> ("Africa, Sub-Saharan", None, False)
      "History"                 -> (None, None, False)
    """
    p = _clean_part(part)
    p = _PLACE_ALIASES.get(p, p)
    m = _QUALIFIED_PAT.match(p)
    if m:
        name, qual = m.group("name"), m.group("qual").strip()
        if "," in qual:
            city, q = (x.strip() for x in qual.rsplit(",", 1))
            state = _QUALIFIER_TO_STATE.get(q)
            if state:
                return f"{city} ({_STATE_TO_QUALIFIER[state]})", state, True
        state = _QUALIFIER_TO_STATE.get(qual)
        if state:
            return f"{name} ({_STATE_TO_QUALIFIER[state]})", state, False
    if p in _US_BARE_CITIES:
        state = _US_BARE_CITIES[p]
        return f"{p} ({_STATE_TO_QUALIFIER[state]})", state, False
    if p in _KNOWN_GEOGRAPHIES:
        return p, None, False
    return None, None, False


def _resolve_parts(heading, pairs=None):
    """
    Resolve every '--' part of one heading, using the preceding part as
    context: a bare name right after a US state resolves as a place in that
    state when the pair is known ("New York (State)--New York" ->
    "New York (N.Y.)"). Returns [(cleaned_part, place, state, within), ...].
    """
    pairs = _PLACES_IN_STATE if pairs is None else pairs
    out, prev_state = [], None
    for raw in _split_parts(heading):
        p = _clean_part(raw)
        if not p:
            continue
        place, state, within = resolve_place(p)
        if prev_state and state is None and not within:
            bare = place or p
            if (prev_state, bare) in pairs:
                place = f"{bare} ({_STATE_TO_QUALIFIER[prev_state]})"
                state = prev_state
        out.append((p, place, state, within))
        prev_state = place if (place in _US_STATE_NAMES and state is None) else None
    return out


def _heading_stages(heading, pairs, forms):
    """
    Run one heading through each normalization step and return every stage:
      (tidied, encoded, placed, final)
      tidied   whitespace and stray punctuation cleaned only
      encoded  + Unicode normalization and em dashes read as '--'
      placed   + place-name variants resolved (see canonicalize_heading)
      final    + capitalization unified to the data's most common spelling
    Keeping the stages lets the audit report say why a form was merged.
    """
    tidied = "--".join(p for p in (_tidy_part(x) for x in str(heading).split("--")) if p)
    resolved = _resolve_parts(heading, pairs)
    encoded = "--".join(part for part, _, _, _ in resolved)
    out = []
    for i, (part, place, state, within) in enumerate(resolved):
        if place is None or within:
            out.append(part)
        elif state is None or i == 0:
            out.append(place)
        else:
            if not out or out[-1] != state:
                out.append(state)
            out.append(place.rsplit(" (", 1)[0])
    placed = "--".join(out)
    final = forms.get(placed.casefold(), placed)
    return tidied, encoded, placed, final


def learn_name_index(subjects):
    """
    Learn everything name merging needs from a Subjects column. Pure function.

      place_pairs    (state, place) pairs from every state-qualified place in
                     the data, plus the seed pairs: "Lafayette (La.)" anywhere
                     lets "Louisiana--Lafayette" resolve to it.
      heading_forms  for headings written in more than one capitalization,
                     the spelling to use: LC-style capitalization first (each
                     part starts with a capital, no all-caps), then the form
                     carried by the most rows.
    """
    counts = pd.Series(subjects).dropna().astype(str).value_counts()
    pairs = set(_SEED_PLACES_IN_STATE)
    for subj in counts.index:
        for chunk in subj.split(";"):
            for raw in _split_parts(chunk):
                place, state, _ = resolve_place(raw)
                if state:
                    pairs.add((state, place.rsplit(" (", 1)[0]))
    pairs = frozenset(pairs)

    spellings = defaultdict(Counter)
    for subj, n in counts.items():
        for chunk in subj.split(";"):
            chunk = chunk.strip().rstrip(".,;: ").strip()
            if chunk:
                placed = _heading_stages(chunk, pairs, {})[2]
                if placed:
                    spellings[placed.casefold()][placed] += n
    def lc_style(form):
        # LC capitalizes the first letter of every part and doesn't use all caps
        return sum(1 for p in form.split("--") if p[:1].isupper() and not p.isupper())

    forms = {
        key: max(c.items(), key=lambda kv: (lc_style(kv[0]), kv[1], kv[0]))[0]
        for key, c in spellings.items() if len(c) > 1
    }
    return NameIndex(pairs, forms)


def configure_name_index(source):
    """
    Set the place pairs and heading spellings used by every subject and
    geographic parser — from a DataFrame/Series of Subjects, or from a
    NameIndex already returned by learn_name_index(). Call once per data
    load, like configure_fy_window(), before any parsing. Returns the index.
    """
    if isinstance(source, NameIndex):
        index = source
    else:
        subjects = source["Subjects"] if isinstance(source, pd.DataFrame) else source
        index = learn_name_index(subjects)
    changed = False
    if index.place_pairs != _PLACES_IN_STATE:
        _PLACES_IN_STATE.clear()
        _PLACES_IN_STATE.update(index.place_pairs)
        changed = True
    if index.heading_forms != _HEADING_FORMS:
        _HEADING_FORMS.clear()
        _HEADING_FORMS.update(index.heading_forms)
        changed = True
    if changed:
        canonicalize_heading.cache_clear()
        # heading_components() reads place pairs through _resolve_parts, so
        # its cache goes stale with the index too.
        heading_components.cache_clear()
        _retention_parse.cache_clear()
    return index


@lru_cache(maxsize=None)
def canonicalize_heading(heading):
    """
    Return the single form a full LC heading is counted under.

    Formatting differences are merged: Unicode encoding ("Treme" typed with a
    precomposed vs. combining accent), em dashes used as subdivision
    delimiters, stray spaces and punctuation, and capitalization.

    Place-name variants are merged following LC practice for where the place
    sits in the string:
      head term     -> qualified form     "New Orleans--History"
                                          -> "New Orleans (La.)--History"
      subdivision   -> State--Place form  "Jazz--New Orleans (La.)"
                                          -> "Jazz--Louisiana--New Orleans"
    Places qualified by a containing city ("Treme (New Orleans, La.)") are
    left as written — they're a different, smaller place.

    Retired or near-duplicate headings are never merged here; see
    possible_heading_variants().
    """
    return _heading_stages(heading, _PLACES_IN_STATE, _HEADING_FORMS)[3]


def heading_terms(heading):
    """
    Split a full heading on '--' into terms, returning places in canonical
    form so a place counts as one term whether it appeared as a head term or
    a subdivision: "Jazz--Louisiana--New Orleans" -> ["Jazz", "Louisiana",
    "New Orleans (La.)"]. Duplicate terms within one heading appear once.
    """
    if not isinstance(heading, str):
        return []
    terms = [place if (place and not within) else part
             for part, place, _, within in _resolve_parts(heading)]
    return list(dict.fromkeys(terms))


# ---------------------------------------------------------------------------
# Subject parsing
# ---------------------------------------------------------------------------

def parse_full_headings(subject_str):
    """
    Extract full LC subject heading strings from a MARC-style Subjects field.

    Input example:
        "African Americans--Suffrage--Southern States.; Voter registration--Southern States."
    Yields:
        ["African Americans--Suffrage--Southern States",
         "Voter registration--Southern States"]

    Each `;`-separated chunk is kept whole (trailing punctuation stripped) rather
    than reduced to the head term, so a subject like 'Politics and government--
    United States' stays distinct from 'Politics and government--France' rather
    than both collapsing into 'Politics and government'.

    Formatting and place-name variants are merged first (see
    canonicalize_heading), so "New Orleans--History" and
    "New Orleans (La.)--History" count as one heading, as do "Jazz--History"
    and "Jazz--history". A heading that appears twice on one record is
    returned once, so its loans aren't double-counted.
    """
    if pd.isna(subject_str) or not str(subject_str).strip():
        return []
    headings = []
    for chunk in str(subject_str).split(";"):
        chunk = chunk.strip().rstrip(".,;: ").strip()
        if chunk:
            canon = canonicalize_heading(chunk)
            if canon:
                headings.append(canon)
    return list(dict.fromkeys(headings))


# ---------------------------------------------------------------------------
# Heading components (head term + topical / geographic / chronological / form
# subdivisions)
# ---------------------------------------------------------------------------
# The Subjects export is plain text, so the MARC subfield codes ($a $x $z $y
# $v) are gone. Components are recovered by position and pattern instead:
#   position 0                          -> Head term ($a)
#   a place (see resolve_place)         -> Geographic subdivision ($z)
#   a common LC form subdivision        -> Form subdivision ($v)
#   a date, date range, or "century"    -> Chronological subdivision ($y)
#   anything else                       -> Topical subdivision ($x)
# Ambiguous cases follow LC usage: "History", "Criticism and interpretation"
# and "Study and teaching" are topical ($x); "Biography", "Juvenile
# literature" and "Early works to 1800" are form ($v). The form list covers
# the free-floating form subdivisions that carry most loans; a rare form
# subdivision not on it is counted as topical.

COMPONENT_TYPES = [
    "Head term",
    "Topical subdivision",
    "Geographic subdivision",
    "Chronological subdivision",
    "Form subdivision",
]

# Matched against the start of a subdivision, so "Personal narratives,
# American" and "Translations into English" are caught by their stems.
FORM_SUBDIVISIONS = (
    "Abstracts", "Anecdotes", "Archives", "Atlases", "Audio-visual aids",
    "Bibliography", "Bio-bibliography", "Biography", "Caricatures and cartoons",
    "Case studies", "Catalogs", "Charts, diagrams, etc", "Chronology",
    "Comic books, strips, etc", "Concordances", "Congresses", "Correspondence",
    "Databases", "Diaries", "Dictionaries", "Directories", "Discography",
    "Drama", "Early works to 1800", "Encyclopedias", "Examinations",
    "Exhibitions", "Facsimiles", "Fiction", "Film catalogs", "Filmography",
    "Folklore", "Guidebooks", "Handbooks, manuals, etc", "Humor", "Indexes",
    "Interviews", "Juvenile fiction", "Juvenile literature", "Juvenile poetry",
    "Laboratory manuals", "Literary collections", "Manuscripts", "Maps",
    "Miscellanea", "Outlines, syllabi, etc", "Pamphlets", "Periodicals",
    "Personal narratives", "Photographs", "Pictorial works", "Poetry",
    "Popular works", "Portraits", "Posters", "Problems, exercises, etc",
    "Quotations", "Readers", "Records and correspondence", "Registers",
    "Reviews", "Rules", "Scores", "Sermons", "Songs and music", "Sources",
    "Speeches", "Statistics", "Study guides", "Surveys", "Tables",
    "Textbooks", "Translations", "Trials, litigation, etc", "Video recordings",
)
_FORM_PAT = re.compile(
    r"^(?:" + "|".join(re.escape(f) for f in FORM_SUBDIVISIONS) + r")\b",
    re.IGNORECASE,
)
_CHRONO_PAT = re.compile(
    r"(\b\d{1,2}(?:st|nd|rd|th)\s+century\b|\b\d{3,4}\b|^to\s+\d|\bB\.C\b)",
    re.IGNORECASE,
)
_CENTURY_PAT = re.compile(r"\b(\d{1,2})(?:st|nd|rd|th)\s+century\b", re.IGNORECASE)
_YEAR_PAT = re.compile(r"\b(\d{3,4})\b")


def _ordinal(n):
    if 10 <= n % 100 <= 20:
        return f"{n}th"
    return f"{n}{ {1: 'st', 2: 'nd', 3: 'rd'}.get(n % 10, 'th') }"


def classify_subdivision(part, is_place=False):
    """Component type for a non-initial heading part (see block comment)."""
    if is_place:
        return "Geographic subdivision"
    if _FORM_PAT.match(part):
        return "Form subdivision"
    if _CHRONO_PAT.search(part):
        return "Chronological subdivision"
    return "Topical subdivision"


@lru_cache(maxsize=None)
def chronological_period(term):
    """
    Roll a chronological subdivision up to a century so periods can be compared.

      "20th century"          -> "20th century"
      "1945-1989"             -> "20th century"
      "Civil War, 1861-1865"  -> "19th century"
      "To 1500"               -> "Up to 1500"
      "1500-1800"             -> "Multi-century (1500-1800)"
      "B.C." dates and anything without a usable year -> "Other / undated"
    """
    if not isinstance(term, str):
        return "Other / undated"
    if re.search(r"\bB\.C\b", term, re.IGNORECASE):
        return "Other / undated"
    m = _CENTURY_PAT.findall(term)
    if m:
        cents = sorted({int(c) for c in m})
        if len(cents) == 1:
            return f"{_ordinal(cents[0])} century"
        return f"Multi-century ({_ordinal(cents[0])}-{_ordinal(cents[-1])})"
    years = [int(y) for y in _YEAR_PAT.findall(term)]
    if not years:
        return "Other / undated"
    if re.match(r"^\s*to\s+\d", term, re.IGNORECASE):
        return f"Up to {years[-1]}"
    lo, hi = min(years), max(years)
    if hi - lo > 100:
        return f"Multi-century ({lo}-{hi})"
    century = ((lo + hi) // 2 - 1) // 100 + 1
    return f"{_ordinal(century)} century"


@lru_cache(maxsize=None)
def heading_components(heading):
    """
    Split one canonical heading into (component_type, term) pairs.

    "African Americans--Civil rights--Louisiana--New Orleans--History--20th century"
      -> [("Head term", "African Americans"),
          ("Topical subdivision", "Civil rights"),
          ("Geographic subdivision", "Louisiana"),
          ("Geographic subdivision", "New Orleans (La.)"),
          ("Topical subdivision", "History"),
          ("Chronological subdivision", "20th century")]

    Places come back in canonical form, as in heading_terms(). A head term that
    is itself a place ("Louisiana--History") is still the head term.
    """
    if not isinstance(heading, str) or not heading:
        return ()
    out = []
    for i, (part, place, _, within) in enumerate(_resolve_parts(heading)):
        is_place = bool(place) and not within
        term = place if is_place else part
        ctype = "Head term" if i == 0 else classify_subdivision(part, is_place)
        out.append((ctype, term))
    return tuple(dict.fromkeys(out))


def parse_subject_components(subject_str):
    """
    Every heading component in a Subjects field, as (head_term, type, term)
    triples. head_term ties each subdivision back to the heading it came from,
    for head-term drill-downs. Duplicate triples within one record are dropped.
    """
    triples = []
    for heading in parse_full_headings(subject_str):
        comps = heading_components(heading)
        if not comps:
            continue
        head = comps[0][1]
        triples.extend((head, ctype, term) for ctype, term in comps)
    return list(dict.fromkeys(triples))


def explode_components(df, value_col="Loans (In House + Not In House)"):
    """
    Long table: one row per (record, component type, term), carrying the
    record's fiscal year, loans, title, and discipline. A term is counted once
    per record per type even when several headings on the record contain it,
    so loans are never double-counted within a component type.

    Columns: _row_id, Loan Fiscal Year, Title, Discipline, <value_col>,
             Head, Component Type, Term
    """
    d = df[["Loan Fiscal Year", "Title", "Discipline", "Subjects", value_col]].copy()
    d["_row_id"] = np.arange(len(d))
    # Parse each distinct Subjects string once — exports repeat them per FY.
    uniq = d["Subjects"].dropna().unique()
    parsed = {s: parse_subject_components(s) for s in uniq}
    d["_comps"] = d["Subjects"].map(parsed)
    d = d[d["_comps"].map(lambda v: isinstance(v, list) and len(v) > 0)]
    long = d.explode("_comps")
    comp = pd.DataFrame(long["_comps"].tolist(), index=long.index,
                        columns=["Head", "Component Type", "Term"])
    long = pd.concat([long.drop(columns=["_comps", "Subjects"]), comp], axis=1)
    return long.reset_index(drop=True)


# ---------------------------------------------------------------------------
# Geographic term detection
# ---------------------------------------------------------------------------

def _classify_geography_region(name):
    """Coarse continent-level bucket for a canonical geographic entity."""
    if name in _US_STATE_NAMES or name in _US_REGIONS:
        return "United States"
    m = _QUALIFIED_PAT.match(name)
    if m and (m.group("qual").strip() in _QUALIFIER_TO_STATE
              or m.group("qual").strip() == "U.S."):
        return "United States"
    if name in _EUROPE:
        return "Europe"
    if name in _MIDEAST:
        return "Middle East / North Africa"
    if name in _ASIA:
        return "Asia"
    if name in _AFRICA:
        return "Africa"
    if name in _AMERICAS:
        return "Americas (non-US)"
    if name in _OCEANIA:
        return "Oceania"
    if name in {"New York", "Washington"}:
        return "United States"
    return "Other/Unclassified"


def parse_geographic_terms(subject_str):
    """
    Extract geographic entities mentioned anywhere in a MARC-style Subjects field.

    Returns a de-duplicated list of canonical place names, so a title mentioning
    Louisiana in three different subject strings still counts toward Louisiana
    just once, and "New Orleans", "New Orleans (La.)", and
    "Louisiana--New Orleans" all count as "New Orleans (La.)".

    Detection, per '--' part (see resolve_place):
      1. Known places (states, countries, regions), after alias resolution
      2. Places with a US state qualifier: "Lafayette (La.)", "Columbus (Ohio)"
         -> the place in canonical form plus its state
      3. Smaller places qualified by city: "Treme (New Orleans, La.)"
         -> the city plus its state
      4. Unambiguous bare US cities: "New Orleans" -> "New Orleans (La.)" + state
      5. LC subdivision form "State--Place" when the data also contains the
         qualified form: "Ohio--Columbus" -> "Columbus (Ohio)" + Ohio
    """
    if pd.isna(subject_str) or not str(subject_str).strip():
        return []

    found = set()
    for chunk in str(subject_str).split(";"):
        for _, place, state, _ in _resolve_parts(chunk):
            if place:
                found.add(place)
            if state:
                found.add(state)
    return sorted(found)


def name_variant_report(df, value_col="Loans (In House + Not In House)"):
    """
    Audit table of every heading or place form that was counted under a
    different form. One row per (type, form in records, counted as), with the
    reason, the number of distinct titles, and the loans carried by those
    rows. Whitespace-only cleanups aren't listed.
    """
    cols = ["Type", "Counted as", "Form in records", "Reason", "Titles", "Loans"]
    if "Subjects" not in df.columns or df.empty:
        return pd.DataFrame(columns=cols)

    records = []
    for subj in df["Subjects"].dropna().unique():
        pairs = set()
        for chunk in str(subj).split(";"):
            chunk = chunk.strip().rstrip(".,;: ").strip()
            if not chunk:
                continue
            tidied, encoded, placed, final = _heading_stages(chunk, _PLACES_IN_STATE, _HEADING_FORMS)
            if final != tidied:
                reasons = []
                if encoded != tidied:
                    reasons.append("Character encoding or dash")
                if placed != encoded:
                    reasons.append("Place name form")
                if final != placed:
                    reasons.append("Capitalization")
                pairs.add(("Subject heading", tidied, final, "; ".join(reasons)))
            for p, place, _, within in _resolve_parts(chunk):
                if place and not within and place != p:
                    pairs.add(("Place", p, place, "Place name form"))
        records.extend((subj, *pr) for pr in pairs)

    if not records:
        return pd.DataFrame(columns=cols)
    m = pd.DataFrame(records, columns=["Subjects", "Type", "Form in records", "Counted as", "Reason"])
    m = m.merge(df[["Subjects", "Title", value_col]], on="Subjects", how="left")
    out = (
        m.groupby(["Type", "Counted as", "Form in records", "Reason"])
        .agg(Titles=("Title", "nunique"), Loans=(value_col, "sum"))
        .reset_index()
    )
    out["Loans"] = out["Loans"].astype(int)
    return out.sort_values(["Type", "Loans"], ascending=[False, False])[cols]


# ---------------------------------------------------------------------------
# Possible heading variants (flagged for review, never merged)
# ---------------------------------------------------------------------------

HEADING_CROSSWALK_FILE = "lcsh_heading_changes.csv"   # optional override file

# LCSH headings the Library of Congress has replaced. Add rows here, or put
# an lcsh_heading_changes.csv with the same columns next to this file (it
# then replaces this list).
HEADING_CROSSWALK_CSV = '''\
old_heading,new_heading,change_type,year,source,note
Aliens,Noncitizens,one-to-one,2021,https://loc.gov/aba/pcc/saco/cpsoed/psd-211115.html,
Illegal aliens,Illegal immigration | Noncitizens,split,2021,https://loc.gov/aba/pcc/saco/cpsoed/psd-211115.html,LC split this heading; a work may belong under either or both.
Aged,Older people,one-to-one,2004,https://www.loc.gov/catdir/cpso/wls04/awls0411.html,"""Aged"" is still a valid MeSH term. Check whether the heading came from MeSH before treating it as retired."
Handicapped,People with disabilities,one-to-one,2001,https://www.loc.gov/catdir/cpso/wls01/awls0146.html,About 530 related headings changed the same way.
Physically handicapped,People with disabilities,one-to-one,2001,https://www.loc.gov/catdir/cpso/wls01/awls0146.html,
Handicapped children,Children with disabilities,one-to-one,2001,https://www.loc.gov/catdir/cpso/wls01/awls0146.html,
Mentally handicapped,People with mental disabilities,one-to-one,2001,https://loc.gov/cds/notices/nothandicapped.html,
Afro-Americans,African Americans,one-to-one,2000,https://loc.gov/cds/notices/notafro.html,
Afro-American {x},African American {x},one-to-one,2000,https://loc.gov/cds/notices/notafro.html,"The adjectival qualifier changed at the same time (e.g., Afro-American women)."
Blacks,Black people,one-to-one,,https://loc.gov/aba/pcc/saco/aframerfun.html,Change year isn't stated on the source page.
Gypsies,Romanies,one-to-one,2000,https://update.lib.berkeley.edu/2013/06/14/library-of-congress-subject-headings-of-interest/,Secondary source (UC Berkeley Library).
Cookery,Cooking | Cookbooks,split,2010,https://www.loc.gov/catdir/cpso/cooking3.pdf,Topical works use Cooking; recipe collections may carry the genre term Cookbooks.
"Cookery, {x}",{x} cooking,one-to-one,2010,https://www.loc.gov/catdir/cpso/cooking3.pdf,"Inverted forms such as Cookery, Cajun."
{x} cookery,{x} cooking,one-to-one,2010,https://www.loc.gov/catdir/cpso/cooking3.pdf,Direct forms such as Indian cookery. Confirm against the authority record.
Moving-pictures,Motion pictures,one-to-one,1987,https://www.loc.gov/loc/lcib/9808/lcsh-lan.html,
Aeroplanes,Airplanes,one-to-one,1970s,https://www.loc.gov/loc/lcib/9808/lcsh-lan.html,
Water-closets,Toilets,one-to-one,1970s,https://www.loc.gov/loc/lcib/9808/lcsh-lan.html,
'''
HeadingChange = namedtuple("HeadingChange", ["old", "new", "change_type", "year", "source", "note"])


@lru_cache(maxsize=4)
def load_heading_crosswalk(path=None):
    """
    Load the retired-heading crosswalk: lcsh_heading_changes.csv next to this
    file when present (extend the list without editing code), otherwise the
    built-in HEADING_CROSSWALK_CSV. Columns: old_heading, new_heading (alternatives
    separated by " | "), change_type (one-to-one / split), year, source, note.
    "{x}" may start or end a heading to match a family of forms, e.g.
    "Cookery, {x}" -> "{x} cooking".
    """
    path = path or os.path.join(os.path.dirname(os.path.abspath(__file__)), HEADING_CROSSWALK_FILE)
    if os.path.exists(path):
        table = pd.read_csv(path, dtype=str, keep_default_na=False)
    else:
        path = "built-in heading list"
        table = pd.read_csv(io.StringIO(HEADING_CROSSWALK_CSV), dtype=str,
                            keep_default_na=False)
    required = {"old_heading", "new_heading", "change_type", "year", "source", "note"}
    missing = required - set(table.columns)
    if missing:
        raise ValueError(f"{path} is missing columns: {sorted(missing)}")
    entries = []
    for r in table.itertuples(index=False):
        old = " ".join(r.old_heading.split())
        if old.count("{x}") > 1 or ("{x}" in old and not (old.startswith("{x}") or old.endswith("{x}"))):
            raise ValueError(f"{path}: '{{x}}' must start or end the heading: {old!r}")
        entries.append(HeadingChange(old, r.new_heading.strip(), r.change_type.strip(),
                                     r.year.strip(), r.source.strip(), r.note.strip()))
    return tuple(entries)


def _crosswalk_matchers(crosswalk):
    exact = {e.old.casefold(): e for e in crosswalk if "{x}" not in e.old}
    patterns = []
    for e in crosswalk:
        if "{x}" in e.old:
            body = "(?P<x>.+)".join(re.escape(piece) for piece in e.old.split("{x}"))
            patterns.append((re.compile(f"^{body}$", re.IGNORECASE), e))
    return exact, patterns


def possible_heading_variants(df, crosswalk=None, value_col="Loans (In House + Not In House)"):
    """
    Flag headings that may be the same concept as another heading but are NOT
    merged, for a person to review:

      Retired LC heading     a heading part matches the crosswalk of headings
                             LC has replaced. "Match in data" shows whether
                             the replacement also occurs, i.e. whether one
                             topic's use is currently split across two rows.
      Hyphen or spacing      headings identical except for hyphens or spaces
      variant                within a part ("Anti-Semitism" / "Antisemitism").

    Operates on counted (canonical) headings, so formatting and place-name
    merges are already applied.
    """
    cols = ["Reason", "Heading in data", "Titles", "Loans", "Possible match",
            "Match in data", "Match loans", "LC change", "Note", "Source"]
    if "Subjects" not in df.columns or df.empty:
        return pd.DataFrame(columns=cols)
    crosswalk = load_heading_crosswalk() if crosswalk is None else crosswalk

    d = df[["Title", "Subjects", value_col]].copy()
    d["_h"] = d["Subjects"].apply(parse_full_headings)
    ex = d.explode("_h")
    ex = ex[ex["_h"].notna() & (ex["_h"] != "")]
    if ex.empty:
        return pd.DataFrame(columns=cols)
    stats = ex.groupby("_h").agg(Titles=("Title", "nunique"), Loans=(value_col, "sum"))
    by_key = {h.casefold(): h for h in stats.index}
    rows = []

    exact, patterns = _crosswalk_matchers(crosswalk)
    for h in stats.index:
        parts = h.split("--")
        for i, part in enumerate(parts):
            hits = []
            if part.casefold() in exact:
                hits.append((exact[part.casefold()], None))
            for rx, e in patterns:
                m = rx.match(part)
                if m:
                    hits.append((e, m.group("x")))
            for e, x in hits:
                candidates = []
                for alt in (a.strip() for a in e.new.split("|") if a.strip()):
                    filled = alt.replace("{x}", x) if x is not None else alt
                    candidates.append("--".join(parts[:i] + [filled] + parts[i + 1:]))
                present = [by_key[c.casefold()] for c in candidates if c.casefold() in by_key]
                rows.append({
                    "Reason": "Retired LC heading" + (" (split)" if e.change_type == "split" else ""),
                    "Heading in data": h,
                    "Titles": int(stats.at[h, "Titles"]),
                    "Loans": int(stats.at[h, "Loans"]),
                    "Possible match": " | ".join(candidates),
                    "Match in data": " | ".join(present) if present else "\u2014",
                    "Match loans": int(stats.loc[present, "Loans"].sum()) if present else 0,
                    "LC change": f"{e.old} \u2192 {e.new}" + (f" ({e.year})" if e.year else ""),
                    "Note": e.note,
                    "Source": e.source,
                })

    groups = defaultdict(list)
    for h in stats.index:
        key = "--".join(re.sub(r"[\s\-]+", "", p) for p in h.casefold().split("--"))
        groups[key].append(h)
    for hs in groups.values():
        if len(hs) < 2:
            continue
        top = max(hs, key=lambda h: (stats.at[h, "Loans"], h))
        for h in hs:
            if h == top:
                continue
            rows.append({
                "Reason": "Hyphen or spacing variant",
                "Heading in data": h,
                "Titles": int(stats.at[h, "Titles"]),
                "Loans": int(stats.at[h, "Loans"]),
                "Possible match": top,
                "Match in data": top,
                "Match loans": int(stats.at[top, "Loans"]),
                "LC change": "", "Note": "", "Source": "",
            })

    if not rows:
        return pd.DataFrame(columns=cols)
    out = pd.DataFrame(rows)[cols].drop_duplicates(subset=["Reason", "Heading in data", "Possible match"])
    out["_live"] = out["Match in data"] != "\u2014"
    return out.sort_values(["_live", "Loans"], ascending=[False, False]).drop(columns="_live")


# ---------------------------------------------------------------------------
# Aggregation
# ---------------------------------------------------------------------------

def _fit_trend(row_values):
    """
    Fit a linear trend y = m*x + b through the fiscal-year loan counts and
    return (slope, mean, r_squared).

    Every year contributes to the slope, so an interior dip or spike changes
    the trend even when the endpoints look identical. R² measures how well
    the straight-line fit actually describes the data — 1.0 means a clean
    monotonic line, values near 0 mean the trend is noisy and shouldn't be
    read as a real trajectory.
    """
    y = np.asarray(row_values, dtype=float)
    x = np.arange(len(y))
    if len(y) < 2 or np.all(y == y[0]):
        return 0.0, float(y.mean()) if len(y) else 0.0, float("nan")
    slope, intercept = np.polyfit(x, y, 1)
    y_pred = intercept + slope * x
    ss_res = float(np.sum((y - y_pred) ** 2))
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    r2 = 1 - ss_res / ss_tot if ss_tot > 0 else float("nan")
    return float(slope), float(y.mean()), r2


def pivot_by_year(df, group_col, value_col="Loans (In House + Not In House)"):
    """
    Sum loans per group per fiscal year, returned wide with FY columns, plus
    trend-based movement metrics computed from ALL fiscal years (not just endpoints):

      - Mean Annual Loans:              average loans across the window
      - Trend Slope (loans/yr):         regression slope through every FY point
                                        (every year contributes)
      - Trend R^2:                      goodness-of-fit for the linear trend.
                                        Close to 1.0 = smooth monotonic line;
                                        close to 0 = bouncy/noisy series where
                                        the % change should not be read as a
                                        trajectory. Blank when the series is
                                        constant.
      - Cumulative % Change (trend):    trend slope projected over the full
                                        window (slope * years) expressed as a
                                        % of the first-FY baseline. Uses every year
                                        via the slope, but keeps the actual first FY
                                        as denominator so the number is
                                        interpretable as a % change from
                                        baseline rather than from a fitted point.
      - Endpoint % Change: the naive two-point comparison, kept
                                        for reference so trend vs. endpoint
                                        can be compared side by side.
    """
    pv = (
        df.groupby([group_col, "Loan Fiscal Year"])[value_col]
        .sum()
        .unstack(fill_value=0)
    )
    for fy in FY_COLS:
        if fy not in pv.columns:
            pv[fy] = 0
    pv = pv[FY_COLS]

    # Vectorized linear trend fit across all rows at once.
    # For a linear regression y = m*x + b with x = [0, 1, ..., n-1] the same
    # for every row, the slope reduces to a matrix-vector product against a
    # precomputed x-centered vector — a ~50x speedup over row-wise np.polyfit
    # on 100k+ groups, which matters for the subject-heading table.
    Y = pv[FY_COLS].to_numpy(dtype=float)
    n_years = Y.shape[1]
    x = np.arange(n_years, dtype=float)
    x_mean = x.mean()
    x_centered = x - x_mean
    xx = float(np.dot(x_centered, x_centered))       # sum(x_centered^2), scalar

    y_mean = Y.mean(axis=1)                          # per-row mean
    Y_centered = Y - y_mean[:, None]
    if xx > 0:
        slope = Y_centered.dot(x_centered) / xx      # per-row slope
    else:
        slope = np.zeros(Y.shape[0])
    intercept = y_mean - slope * x_mean
    Y_pred = intercept[:, None] + slope[:, None] * x[None, :]

    ss_res = np.sum((Y - Y_pred) ** 2, axis=1)
    ss_tot = np.sum(Y_centered ** 2, axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        r2 = np.where(ss_tot > 0, 1.0 - ss_res / ss_tot, np.nan)

    pv["Trend Slope (loans/yr)"] = slope
    pv["Mean Annual Loans"] = y_mean
    pv["Trend R^2"] = r2

    baseline = pv[FIRST_FY].replace(0, pd.NA)

    pv["Cumulative % Change (trend)"] = (
        (pv["Trend Slope (loans/yr)"] * (n_years - 1)) / baseline * 100
    ).replace([float("inf"), float("-inf")], pd.NA)

    pv["Endpoint % Change"] = (
        (pv[LAST_FY] - pv[FIRST_FY]) / baseline * 100
    ).replace([float("inf"), float("-inf")], pd.NA)

    pv["Absolute Change"] = pv[LAST_FY] - pv[FIRST_FY]

    pv["Trend Slope (loans/yr)"] = pv["Trend Slope (loans/yr)"].round(2)
    pv["Mean Annual Loans"] = pv["Mean Annual Loans"].round(1)
    pv["Trend R^2"] = pv["Trend R^2"].round(3)

    return pv.reset_index()


# Column names added by add_trend_context(); importers use these constants so
# a rename happens in one place.
REL_TREND_COL = "% Change vs. Overall Circ (trend)"
CONFIDENCE_COL = "Trend Confidence"
R2_CONFIDENT = 0.5


def fy_totals(df, value_col="Loans (In House + Not In House)"):
    """Total loans per fiscal year from an UN-exploded frame, indexed by FY_COLS."""
    return (df.groupby("Loan Fiscal Year")[value_col].sum()
            .reindex(FY_COLS, fill_value=0).astype(float))


def add_trend_context(pv, totals):
    """
    Add two columns to a pivot_by_year() result:

      % Change vs. Overall Circ (trend)
          The same cumulative trend fit, run on each group's SHARE of total
          loans instead of raw loans. It separates "this subject is losing
          ground" from "everything circulated less": if all print use fell 20%
          and a subject fell 20%, its raw trend is -20% but this column is ~0.
          Positive = gaining share of circulation; negative = losing share.

      Trend Confidence
          "Consistent" when R^2 >= 0.5, "Noisy" below it, "Flat" for a
          constant series, and "2 FYs only" when the window has two years
          (any line fits two points exactly, so R^2 says nothing there).

    `totals` must come from the un-exploded data (see fy_totals) so that a
    record with several headings isn't counted several times in the
    denominator.
    """
    pv = pv.copy()
    n = len(FY_COLS)
    tot = totals.reindex(FY_COLS).to_numpy(dtype=float)
    if n >= 2 and np.all(tot > 0):
        S = pv[FY_COLS].to_numpy(dtype=float) / tot[None, :]
        x = np.arange(n, dtype=float)
        xc = x - x.mean()
        slope = (S - S.mean(axis=1)[:, None]).dot(xc) / float(xc.dot(xc))
        base = S[:, 0]
        with np.errstate(invalid="ignore", divide="ignore"):
            rel = np.where(base > 0, slope * (n - 1) / base * 100.0, np.nan)
        pv[REL_TREND_COL] = np.round(rel, 1)
    else:
        pv[REL_TREND_COL] = np.nan

    r2 = pd.to_numeric(pv["Trend R^2"], errors="coerce")
    if n == 2:
        conf = pd.Series("2 FYs only", index=pv.index)
    else:
        conf = pd.Series(np.where(r2 >= R2_CONFIDENT, "Consistent", "Noisy"),
                         index=pv.index)
    conf[r2.isna()] = "Flat"
    pv[CONFIDENCE_COL] = conf
    return pv


# ---------------------------------------------------------------------------
# Charting
# ---------------------------------------------------------------------------

def _bar_color(pct):
    if pd.isna(pct):
        return ZERO_COLOR
    if pct > 0:
        return POS_COLOR
    if pct < 0:
        return NEG_COLOR
    return ZERO_COLOR


def plot_change_chart(df, label_col, pct_col, title, outpath,
                      min_baseline_col=None, min_baseline=0,
                      top_n=None):
    """
    Horizontal bar chart of % change per category, matching the reference style.

    - df: long-form frame with a label column and a % change column
    - label_col: name of the column whose values become the y-axis labels
    - pct_col: name of the column holding the % change
    - min_baseline_col + min_baseline: optionally require baseline (e.g. FY-2023 loans >= N)
    - top_n: if set, keep only the N most extreme (by absolute % change) rows
    """
    plot_df = df.copy()

    if min_baseline_col is not None:
        plot_df = plot_df[plot_df[min_baseline_col] >= min_baseline]

    plot_df = plot_df.dropna(subset=[pct_col])
    if plot_df.empty:
        print(f"  [skip] no rows to chart for '{title}'")
        return

    if top_n is not None and len(plot_df) > top_n:
        plot_df = plot_df.reindex(
            plot_df[pct_col].abs().sort_values(ascending=False).index
        ).head(top_n)

    _render_bar_chart(plot_df, label_col, pct_col, title, outpath)


def plot_risers_and_decliners(df, label_col, pct_col, title, outpath,
                              min_baseline_col=None, min_baseline=0,
                              top_up=12, top_down=12):
    """
    Like plot_change_chart, but guarantees BOTH directions are visible: the top N
    positive movers and the top N negative movers are combined and charted together.
    """
    plot_df = df.copy()
    if min_baseline_col is not None:
        plot_df = plot_df[plot_df[min_baseline_col] >= min_baseline]
    plot_df = plot_df.dropna(subset=[pct_col])
    # Column may be object dtype if pd.NA got mixed in; coerce for nlargest/nsmallest
    plot_df[pct_col] = pd.to_numeric(plot_df[pct_col], errors="coerce")
    plot_df = plot_df.dropna(subset=[pct_col])

    risers = plot_df[plot_df[pct_col] > 0].nlargest(top_up, pct_col)
    decliners = plot_df[plot_df[pct_col] < 0].nsmallest(top_down, pct_col)

    combined = pd.concat([risers, decliners]).drop_duplicates(subset=[label_col])
    if combined.empty:
        print(f"  [skip] no rows to chart for '{title}'")
        return

    _render_bar_chart(combined, label_col, pct_col, title, outpath)


def _render_bar_chart(plot_df, label_col, pct_col, title, outpath):
    plot_df = plot_df.sort_values(by=pct_col, ascending=False)

    height = max(5, 0.42 * len(plot_df) + 2)
    fig, ax = plt.subplots(figsize=(12, height))

    colors = [_bar_color(v) for v in plot_df[pct_col]]
    bars = ax.barh(plot_df[label_col], plot_df[pct_col], color=colors, height=0.7,
                   edgecolor="white", linewidth=0.5)

    ax.axvline(0, color="#333333", linestyle="--", linewidth=1)

    max_abs = plot_df[pct_col].abs().max()
    pad = max(max_abs * 0.02, 0.5)
    for bar, val in zip(bars, plot_df[pct_col]):
        x = bar.get_width()
        label = f"{val:+.1f}%"
        if x >= 0:
            ax.text(x + pad, bar.get_y() + bar.get_height() / 2, label,
                    va="center", ha="left", fontsize=9.5)
        else:
            ax.text(x - pad, bar.get_y() + bar.get_height() / 2, label,
                    va="center", ha="right", fontsize=9.5)

    ax.set_title(title, fontsize=13, fontweight="bold", pad=16)
    ax.set_xlabel(
        f"Cumulative % Change (trend fit across {FIRST_FY}\u2013{LAST_FY})",
        fontsize=11, labelpad=8,
    )
    ax.invert_yaxis()
    ax.grid(axis="x", linestyle=":", alpha=0.5)

    limit = max_abs * 1.25 if max_abs > 0 else 10
    ax.set_xlim(-limit, limit)

    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)

    plt.tight_layout()
    plt.savefig(outpath, dpi=180, bbox_inches="tight")
    plt.close()
    print(f"  -> {outpath}")


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------

def load_data(path):
    print(f"Loading {path} ...")
    df = pd.read_csv(path)
    required = {
        "Title", "Loan Fiscal Year", "Author", "Call Number",
        "Subjects", "Loans (In House + Not In House)",
    }
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Input is missing required columns: {missing}")
    df["LC_Class"] = df["Call Number"].apply(get_class)
    df["LC_Subclass"] = df["Call Number"].apply(get_subclass)
    df["Discipline"] = df["LC_Subclass"].apply(categorize_discipline)
    # Detect fiscal-year window from the data and populate module-level
    # FY_COLS / FIRST_FY / LAST_FY / FY_SHORT so every downstream function
    # keys off the actual data instead of hardcoded years.
    fy_cols = configure_fy_window(df)
    print(f"  Detected fiscal-year window: {fy_cols}")
    # Learn place pairs and heading spellings so name variants merge before counting.
    index = configure_name_index(df)
    print(f"  Learned {len(index.place_pairs - _SEED_PLACES_IN_STATE):,} place-within-state "
          f"pair(s) and {len(index.heading_forms):,} multi-capitalization heading(s)")
    if len(fy_cols) < 2:
        raise ValueError(
            f"The command-line run needs at least 2 fiscal years for trend "
            f"analysis; found {fy_cols}. For single-year snapshot use the "
            f"Streamlit dashboard (streamlit run analysis_dashboard.py)."
        )
    return df


def run_lc_analysis(df, outdir):
    print("\n== LC change analysis ==")

    # ---- LC Class (single letter) ---------------------------------------
    class_df = pivot_by_year(df, "LC_Class")
    class_df["Description"] = class_df["LC_Class"].map(
        lambda c: LC_CLASS_DESC.get(c, f"{c} - Class {c}")
    )
    class_df["Discipline"] = class_df["LC_Class"].apply(categorize_discipline)
    class_df = class_df[
        ["Discipline", "LC_Class", "Description", *FY_COLS,
         "Mean Annual Loans", "Trend Slope (loans/yr)", "Trend R^2",
         "Cumulative % Change (trend)", "Endpoint % Change",
         "Absolute Change"]
    ]
    class_csv = os.path.join(outdir, "lc_class_circulation_shifts.csv")
    class_df.to_csv(class_csv, index=False)
    print(f"  -> {class_csv}")

    # Overall LC Class chart (matches the reference PNG style)
    plot_change_chart(
        class_df, "Description", "Cumulative % Change (trend)",
        f"Shift in Physical Book Usage by LC Class\n"
        f"(Cumulative Trend Across {FIRST_FY}\u2013{LAST_FY})",
        os.path.join(outdir, "lc_class_shifts_overall.png"),
    )

    # One LC Class chart per discipline
    for disc in DISCIPLINE_ORDER:
        subset = class_df[class_df["Discipline"] == disc]
        if subset.empty:
            continue
        safe = disc.lower().replace(" & ", "_and_").replace(" ", "_").replace("/", "_")
        plot_change_chart(
            subset, "Description", "Cumulative % Change (trend)",
            f"LC Class Usage Shift \u2014 {disc}\n"
            f"(Cumulative Trend Across {FIRST_FY}\u2013{LAST_FY})",
            os.path.join(outdir, f"lc_class_shifts_{safe}.png"),
        )

    # ---- LC Subclass (detail) -------------------------------------------
    sub_df = pivot_by_year(df, "LC_Subclass")
    sub_df["Description"] = sub_df["LC_Subclass"].map(
        lambda s: LC_SUBCLASS_DESC.get(s, f"{s} - Subclass {s}")
    )
    sub_df["Discipline"] = sub_df["LC_Subclass"].apply(categorize_discipline)
    sub_df = sub_df[
        ["Discipline", "LC_Subclass", "Description", *FY_COLS,
         "Mean Annual Loans", "Trend Slope (loans/yr)", "Trend R^2",
         "Cumulative % Change (trend)", "Endpoint % Change",
         "Absolute Change"]
    ].sort_values(["Discipline", "LC_Subclass"])
    sub_csv = os.path.join(outdir, "lc_subclass_circulation_shifts.csv")
    sub_df.to_csv(sub_csv, index=False)
    print(f"  -> {sub_csv}")

    # ---- LC Subclass "biggest movers" charts ----------------------------
    plot_change_chart(
        sub_df, "Description", "Cumulative % Change (trend)",
        f"LC Subclasses with the Greatest Cumulative Movement \u2014 Overall\n"
        f"(top 15 by |trend % change| | min 50 loans in {FIRST_FY})",
        os.path.join(outdir, "lc_subclass_top_movers_overall.png"),
        min_baseline_col=FIRST_FY, min_baseline=50, top_n=15,
    )

    for disc in DISCIPLINE_ORDER:
        subset = sub_df[sub_df["Discipline"] == disc]
        if subset.empty:
            continue
        baseline_here = 25 if disc in {"Other/Unknown"} else 30
        safe = disc.lower().replace(" & ", "_and_").replace(" ", "_").replace("/", "_")
        plot_change_chart(
            subset, "Description", "Cumulative % Change (trend)",
            f"LC Subclasses with the Greatest Cumulative Movement \u2014 {disc}\n"
            f"(top 15 by |trend % change| | min {baseline_here} loans in {FIRST_FY})",
            os.path.join(outdir, f"lc_subclass_top_movers_{safe}.png"),
            min_baseline_col=FIRST_FY, min_baseline=baseline_here, top_n=15,
        )

    return class_df, sub_df


def run_subject_analysis(df, outdir, top_up=12, top_down=12,
                         min_baseline_loans=25):
    """
    Explode Subjects into FULL heading strings (not just head terms), aggregate
    loans per heading per FY, then chart both the top risers and top decliners
    overall and per discipline.

    Full headings preserve subdivision detail — 'Politics and government--
    United States' stays distinct from 'Politics and government--France' rather
    than both collapsing into 'Politics and government', which avoids the
    over-attribution problem where common head terms get credited across
    thousands of unrelated books.
    """
    print("\n== Subject term change analysis (full headings) ==")

    df = df.copy()
    df["FullHeadings"] = df["Subjects"].apply(parse_full_headings)
    exploded = df.explode("FullHeadings").rename(
        columns={"FullHeadings": "Subject"}
    )
    exploded = exploded[exploded["Subject"].notna() & (exploded["Subject"] != "")]

    subj_df = pivot_by_year(exploded, "Subject")

    disc_totals = (
        exploded.groupby(["Subject", "Discipline"])["Loans (In House + Not In House)"]
        .sum()
        .reset_index()
    )
    dominant = (
        disc_totals.sort_values("Loans (In House + Not In House)", ascending=False)
        .drop_duplicates("Subject")
        [["Subject", "Discipline"]]
    )
    subj_df = subj_df.merge(dominant, on="Subject", how="left")
    subj_df = subj_df[
        ["Discipline", "Subject", *FY_COLS,
         "Mean Annual Loans", "Trend Slope (loans/yr)", "Trend R^2",
         "Cumulative % Change (trend)", "Endpoint % Change",
         "Absolute Change"]
    ]

    subj_csv = os.path.join(outdir, "subject_term_shifts.csv")
    subj_df.sort_values("Trend Slope (loans/yr)",
                        ascending=False).to_csv(subj_csv, index=False)
    print(f"  -> {subj_csv}")

    # Overall risers + decliners
    plot_risers_and_decliners(
        subj_df, "Subject", "Cumulative % Change (trend)",
        f"Subject Headings \u2014 Biggest Cumulative Risers & Decliners (Overall)\n"
        f"(top {top_up} up + top {top_down} down | trend across all FYs | "
        f"min {min_baseline_loans} loans in {FIRST_FY})",
        os.path.join(outdir, "subject_shifts_overall.png"),
        min_baseline_col=FIRST_FY, min_baseline=min_baseline_loans,
        top_up=top_up, top_down=top_down,
    )

    # Per-discipline risers + decliners
    for disc in DISCIPLINE_ORDER:
        subset = subj_df[subj_df["Discipline"] == disc]
        if subset.empty:
            continue
        baseline_here = max(10, int(min_baseline_loans * 0.4))
        safe = disc.lower().replace(" & ", "_and_").replace(" ", "_").replace("/", "_")
        plot_risers_and_decliners(
            subset, "Subject", "Cumulative % Change (trend)",
            f"Subject Headings \u2014 Biggest Cumulative Risers & Decliners \u2014 {disc}\n"
            f"(top {top_up} up + top {top_down} down | trend across all FYs | "
            f"min {baseline_here} loans in {FIRST_FY})",
            os.path.join(outdir, f"subject_shifts_{safe}.png"),
            min_baseline_col=FIRST_FY, min_baseline=baseline_here,
            top_up=top_up, top_down=top_down,
        )

    return subj_df


def component_summary(long, value_col="Loans (In House + Not In House)"):
    """
    One row per component type: how many distinct terms, how many records
    carry at least one, and the loans on those records. `long` is an
    explode_components() result (already filtered to the wanted FYs).
    """
    rows = []
    n_records = long["_row_id"].nunique()
    for ctype in COMPONENT_TYPES:
        sub = long[long["Component Type"] == ctype]
        per_rec = sub.drop_duplicates("_row_id")
        top = (sub.groupby("Term")[value_col].sum().sort_values(ascending=False))
        rows.append({
            "Component Type": ctype,
            "Distinct Terms": sub["Term"].nunique(),
            "Records with Component": per_rec["_row_id"].nunique(),
            "% of Records with Subjects": round(
                per_rec["_row_id"].nunique() / n_records * 100, 1) if n_records else 0.0,
            "Loans on Those Records": int(per_rec[value_col].sum()),
            "Most-Used Term": top.index[0] if len(top) else "",
            "Most-Used Term Loans": int(top.iloc[0]) if len(top) else 0,
        })
    return pd.DataFrame(rows)


def component_shifts(long, totals, ctype, value_col="Loans (In House + Not In House)"):
    """Trend table for one component type, with dominant discipline and titles."""
    sub = long[long["Component Type"] == ctype].drop_duplicates(
        ["_row_id", "Term"])
    if sub.empty:
        return pd.DataFrame()
    out = add_trend_context(pivot_by_year(sub, "Term", value_col), totals)
    dom = (sub.groupby(["Term", "Discipline"])[value_col].sum().reset_index()
           .sort_values(value_col, ascending=False)
           .drop_duplicates("Term")[["Term", "Discipline"]])
    titles = sub.groupby("Term")["Title"].nunique().rename("Titles").reset_index()
    out = out.merge(dom, on="Term", how="left").merge(titles, on="Term", how="left")
    if ctype == "Chronological subdivision":
        out["Period"] = out["Term"].map(chronological_period)
    out.insert(0, "Component Type", ctype)
    return out


def run_component_analysis(df, outdir):
    """
    Break every heading into its components (head term, topical, geographic,
    chronological, form) and write a composition summary plus one trend table
    covering all component types.
    """
    print("\n== Subject heading component analysis ==")
    long = explode_components(df)
    if long.empty:
        print("  (no subject headings found)")
        return pd.DataFrame()
    totals = fy_totals(df)

    summary = component_summary(long)
    path = os.path.join(outdir, "subject_component_summary.csv")
    summary.to_csv(path, index=False)
    print(f"  -> {path}")

    tables = [component_shifts(long, totals, c) for c in COMPONENT_TYPES]
    shifts = pd.concat([t for t in tables if not t.empty], ignore_index=True)
    path = os.path.join(outdir, "subject_component_shifts.csv")
    shifts.sort_values(["Component Type", "Mean Annual Loans"],
                       ascending=[True, False]).to_csv(path, index=False)
    print(f"  -> {path}")
    return shifts


# ---------------------------------------------------------------------------
# Retention criteria: which subject terms circulate consistently enough to
# protect in a weeding project
# ---------------------------------------------------------------------------
# A term qualifies when its use is steady, not just high. Over the chosen
# window (complete fiscal years only), each term is scored on four tests:
#   1. used in every year;
#   2. at least N loans in its weakest year (a floor, not an average);
#   3. coefficient of variation (std. dev. / mean of yearly loans) at most X,
#      so a one-year spike doesn't qualify;
#   4. share-of-circulation trend at least Y %/yr, so a term steadily losing
#      ground doesn't qualify just because it was big at the start.
# Topical terms are scored at the head-term level, counting each record once
# per head term. Genre/form terms are scored separately; film and video terms
# are set aside. Head terms with very many distinct headings ("umbrella"
# terms such as United States) are too broad to apply whole, so their
# headings are scored one by one and only the passing ones are listed.

# Bump whenever the engine changes what a cached dashboard step returns:
# how the upload is prepared (LC class, discipline, ...) or what the
# retention functions return. The dashboard passes it into load_circulation()
# and the retention wrappers, because st.cache_data only notices edits to a
# wrapper's own code: Streamlit Cloud reloads new code without clearing the
# cache, so a result built by older engine code would otherwise be reused.
# Steps further down hash the loaded data, so they follow automatically.
ENGINE_VERSION = 5

RETENTION_DEFAULTS = {
    "core_min": 10, "core_cv": 0.40, "core_trend": -10.0,
    "sup_min": 5, "sup_cv": 0.50, "sup_trend": -15.0,
    "umbrella": 150, "sub_min": 5,
}
RETENTION_PRESETS = {
    # name: (min loans in weakest year, max CV, min share trend %/yr)
    "Strict": (15, 0.30, -5.0),
    "Recommended": (10, 0.40, -10.0),
    "Generous": (5, 0.50, -15.0),
}
TIER_ORDER = ["Core", "Supporting", "Review", "Not a criterion"]
PARTIAL_YEAR_SHARE = 0.5   # a year below half the median year's loans is partial

_VOCAB_PREFIX = re.compile(r"^\s*\(([A-Za-z]+)\)\s*")

# Genre/form terms (LCGFT and the older LCSH form headings) that turn up as
# head terms. A "(lcgft)" source prefix marks a term as genre/form too.
_GENRE_TERMS = frozenset("""
Novels|Psychological fiction|Biographies|Historical fiction|Domestic fiction|
Autobiographies|Graphic novels|Exhibition catalogs|Essays|Fiction|Short stories|
Poetry|Science fiction|Illustrated works|Coming-of-age fiction|Literary criticism|
Romance fiction|Fantasy fiction|Comics (Graphic works)|Informational works|
Thrillers (Fiction)|Bildungsromans|Love stories|Picture books|Suspense fiction|
Horror fiction|Young adult fiction|Humorous fiction|Monologues|Interviews|
Self-help publications|Political fiction|Photobooks|Drama|
Detective and mystery fiction|Biographical fiction|Examination questions|
Textbooks|Dictionaries|Encyclopedias|Atlases|Periodicals|Handbooks and manuals|
Catalogs|Anthologies|Speculative fiction|Epistolary fiction|Experimental fiction|
Satirical literature|Allegories|Plays (Performed works)|Comedy plays|
Tragedies (Drama)|Historical drama|Diaries|Personal correspondence|
Travel writing|Dystopian fiction|Magic realist fiction|Gothic fiction|
Noir fiction|War fiction|Sea fiction|Psychological thrillers|Erotic fiction|
Christian fiction|Western fiction|Adventure fiction|Spy fiction|Legal fiction|
Medical fiction|Paranormal fiction|Mystery fiction|Novellas|Prose poems|
Free verse|Sonnets|Haiku|Literary collections|
Conference papers and proceedings|Study guides|Guidebooks|Cookbooks|Fables|
Fairy tales|Folk tales|Legends|Myths|Sacred books|Scores|Statistics|Maps|
Records (Documents)|Sources|Art music|Popular music|Instrumental music|
Vocal music|Piano music|Chamber music|Songs|Operas|Symphonies
""".replace("\n", "").split("|"))
_GENRE_TERMS_LOWER = frozenset(t.lower() for t in _GENRE_TERMS)
_GENRE_PAT = re.compile(
    r"(\bfiction\b(?!.*in literature)|\bcomics\b|\bstories\b|^Personal narratives$|"
    r"^(Sonatas|Suites|Concertos|Symphonies|Quartets|Trios|Quintets|Variations)\b)",
    re.IGNORECASE)
_AV_PAT = re.compile(
    r"\b(Feature films|Fiction films|Nonfiction films|Documentary films|"
    r"Comedy films|Drama films|Horror films|Animated films|Short films|"
    r"Film adaptations|Video recordings|Films for (the )?(hard of hearing|hearing impaired)|"
    r"Television (programs|series|adaptations|mini-series)|Foreign films|"
    r"Experimental films|Science fiction films|Thriller films|Romance films|"
    r"Action and adventure films|Biographical films|Historical films|War films|"
    r"Musical films|Silent films|Ethnographic films)\b|\(Motion pictures?\)",
    re.IGNORECASE)


def heading_kind(heading, vocab=""):
    """'Subject', 'Genre/form', or 'AV / film' for one heading."""
    if _AV_PAT.search(heading):
        return "AV / film"
    head = heading.split("--", 1)[0].strip()
    if head.lower().endswith(" films"):
        return "AV / film"
    if (vocab.lower() == "lcgft" or head.lower() in _GENRE_TERMS_LOWER
            or _GENRE_PAT.search(head)):
        return "Genre/form"
    return "Subject"


@lru_cache(maxsize=None)
def _retention_parse(subject_str):
    """
    (heading, kind, head_term) for each heading in a Subjects field.

    A vocabulary tag such as "(lcgft)" is set aside while the heading is
    cleaned up and split, then put back on both the heading and its head term,
    so "(lcgft)Drama" (a work that is a drama) and "Drama" (a work about
    drama) stay separate terms, as in every other tab.
    """
    out = []
    for chunk in str(subject_str).split(";"):
        chunk = chunk.strip().rstrip(".,;: ").strip()
        m = _VOCAB_PREFIX.match(chunk)
        vocab = m.group(1) if m else ""
        if m:
            chunk = chunk[m.end():].strip()
        if not chunk:
            continue
        heading = canonicalize_heading(chunk)
        if not heading:
            continue
        comps = heading_components(heading)
        head = comps[0][1] if comps else heading.split("--", 1)[0]
        kind = heading_kind(heading, vocab)
        if vocab:
            tag = f"({vocab})"
            heading, head = tag + heading, tag + head
        out.append((heading, kind, head))
    return tuple(dict.fromkeys(out))


def detect_partial_years(df, value_col="Loans (In House + Not In House)",
                         share=PARTIAL_YEAR_SHARE):
    """Fiscal years whose total loans fall below `share` of the median year."""
    tot = df.groupby("Loan Fiscal Year")[value_col].sum()
    if len(tot) < 3:
        return []
    med = float(tot.median())
    return sorted(fy for fy, v in tot.items() if med > 0 and v < share * med)


def retention_long(df, value_col="Loans (In House + Not In House)"):
    """
    One row per (record, heading) with Kind and Head term. The parse is
    cached per distinct Subjects string; call this on the whole upload once.
    """
    d = df[["Loan Fiscal Year", "Title", "Discipline", "Subjects", value_col]].copy()
    d["_row_id"] = np.arange(len(d))
    d = d[d["Subjects"].notna()]
    parsed = {s: _retention_parse(s) for s in d["Subjects"].unique()}
    d["_h"] = d["Subjects"].map(parsed)
    d = d[d["_h"].map(len) > 0].explode("_h")
    cols = pd.DataFrame(d["_h"].tolist(), index=d.index,
                        columns=["Heading", "Kind", "Head term"])
    return (pd.concat([d.drop(columns=["_h", "Subjects"]), cols], axis=1)
            .reset_index(drop=True))


def _consistency_metrics(sub, key, years, totals, value_col):
    """
    Yearly loans and the four test metrics for each value of `key`.
    `sub` must already be de-duplicated to one row per (record, key).
    """
    pv = (sub.pivot_table(index=key, columns="Loan Fiscal Year", values=value_col,
                          aggfunc="sum", fill_value=0)
          .reindex(columns=years, fill_value=0))
    Y = pv.to_numpy(dtype=float)
    out = pv.astype(int).reset_index()
    mean = Y.mean(axis=1)
    out["Years Used"] = (Y > 0).sum(axis=1)
    out["Total Loans"] = Y.sum(axis=1).astype(int)
    out["Avg Loans / Yr"] = mean.round(1)
    out["Lowest Year"] = Y.min(axis=1).astype(int)
    tot = totals.reindex(years).to_numpy(dtype=float)
    with np.errstate(invalid="ignore", divide="ignore"):
        out["CV"] = np.where(mean > 0, Y.std(axis=1) / mean, np.nan).round(2)
        S = Y / tot[None, :]
        x = np.arange(len(years), dtype=float) - (len(years) - 1) / 2.0
        slope = (S - S.mean(axis=1, keepdims=True)).dot(x) / float(x.dot(x))
        smean = S.mean(axis=1)
        out["Share Trend (%/yr)"] = np.where(smean > 0, slope / smean * 100.0,
                                             np.nan).round(1)
    titles = sub.groupby(key)["Title"].nunique()
    out["Titles"] = out[key].map(titles).fillna(0).astype(int)
    dom = (sub.groupby([key, "Discipline"])[value_col].sum().reset_index()
           .sort_values(value_col, ascending=False).drop_duplicates(key)
           .set_index(key)["Discipline"])
    out.insert(1, "Discipline", out[key].map(dom))
    return out


def retention_base(long, df, years, value_col="Loans (In House + Not In House)"):
    """
    Metric tables for the chosen years (tiers are assigned separately, so
    threshold changes don't recompute this). Returns a dict:
      head_terms  topical head terms (record counted once per head term)
      genre       genre/form head terms
      subdivided  every subdivided heading (film/video excluded)
      av_terms    number of film/video headings set aside
    """
    years = list(years)
    lw = long[long["Loan Fiscal Year"].isin(years)]
    totals = (df[df["Loan Fiscal Year"].isin(years)]
              .groupby("Loan Fiscal Year")[value_col].sum()
              .reindex(years, fill_value=0).astype(float))
    subj = lw[lw["Kind"] == "Subject"]
    ht = _consistency_metrics(subj.drop_duplicates(["_row_id", "Head term"]),
                              "Head term", years, totals, value_col)
    n_head = subj.groupby("Head term")["Heading"].nunique()
    ht["Distinct Headings"] = ht["Head term"].map(n_head).astype(int)
    # Genre/form terms are scored as standalone terms. A subdivided heading
    # under a genre head term ("Poetry--History and criticism") stays out of
    # both tables: it is about the genre rather than an instance of it.
    gen = lw[(lw["Kind"] == "Genre/form")
             & ~lw["Heading"].str.contains("--", regex=False)]
    gt = (_consistency_metrics(gen.drop_duplicates(["_row_id", "Heading"]),
                               "Heading", years, totals, value_col)
          .rename(columns={"Heading": "Genre/form term"})
          if not gen.empty else pd.DataFrame())
    # Every subdivided heading in the collection (topical or under a genre/form
    # main heading; film and video set aside), scored once and then sorted
    # into umbrella criteria, headings covered by a Core main heading, and
    # headings that add protection (see assign_retention_tiers).
    sd_src = lw[(lw["Kind"] != "AV / film")
                & lw["Heading"].str.contains("--", regex=False)]
    sd = (_consistency_metrics(sd_src.drop_duplicates(["_row_id", "Heading"]),
                               "Heading", years, totals, value_col)
          if not sd_src.empty else pd.DataFrame(columns=["Heading"]))
    first = sd_src.drop_duplicates("Heading").set_index("Heading")
    sd.insert(1, "Main heading", sd["Heading"].map(first["Head term"]))
    return {"head_terms": ht, "genre": gt, "subdivided": sd,
            "av_terms": int(lw.loc[lw["Kind"] == "AV / film", "Heading"].nunique()),
            "years": years, "totals": totals}


SUBDIVIDED_COVERAGE = [
    "Criterion (umbrella)",          # main heading too broad to protect whole
    "Covered by Core main heading",  # already protected by its main heading
    "Adds protection",               # main heading isn't Core; this heading is
]


def _passes(t, min_loans, max_cv, min_trend, n_years):
    return ((t["Years Used"] >= n_years) & (t["Lowest Year"] >= min_loans)
            & (t["CV"] <= max_cv) & (t["Share Trend (%/yr)"] >= min_trend))


def assign_retention_tiers(base, s=None):
    """
    Tier every head term, flag umbrella terms, and sort the steady subdivided
    headings by what they add. `s` overrides RETENTION_DEFAULTS.
    Returns (head_terms, subdivided, genre).

    subdivided: every subdivided heading with steady use (loans every year,
    at least `sub_min` in the slowest year, Core CV and trend limits), ranked
    by total loans, with a Coverage column:
      Criterion (umbrella)          main heading is Core but too broad to
                                    protect whole, so this heading is the
                                    retention criterion
      Covered by Core main heading  already protected by its main heading
      Adds protection               main heading isn't Core (or is a genre
                                    term), so this heading catches steady use
                                    the main-heading tiers miss
    """
    s = {**RETENTION_DEFAULTS, **(s or {})}
    n = len(base["years"])
    ht = base["head_terms"].copy()
    core = _passes(ht, s["core_min"], s["core_cv"], s["core_trend"], n)
    sup = _passes(ht, s["sup_min"], s["sup_cv"], s["sup_trend"], n)
    ht.insert(0, "Tier", np.select(
        [ht["Years Used"] < n, core, sup],
        ["Not a criterion", "Core", "Supporting"], default="Review"))
    ht.insert(2, "Umbrella", np.where(ht["Distinct Headings"] >= s["umbrella"],
                                      "Umbrella", ""))
    ht["_o"] = ht["Tier"].map({t: i for i, t in enumerate(TIER_ORDER)})
    ht = (ht.sort_values(["_o", "Avg Loans / Yr"], ascending=[True, False])
          .drop(columns="_o").reset_index(drop=True))

    sd = base["subdivided"]
    if "Years Used" in sd.columns and not sd.empty:
        sd = sd[_passes(sd, s["sub_min"], s["core_cv"], s["core_trend"], n)].copy()
    else:
        sd = sd.iloc[0:0].copy()
    tier = ht.set_index("Head term")["Tier"]
    umb = set(ht.loc[(ht["Tier"] == "Core") & (ht["Umbrella"] == "Umbrella"),
                     "Head term"])
    main_tier = sd["Main heading"].map(tier)
    sd.insert(0, "Coverage", np.select(
        [sd["Main heading"].isin(umb), main_tier == "Core"],
        SUBDIVIDED_COVERAGE[:2], default=SUBDIVIDED_COVERAGE[2]))
    sd.insert(3, "Main Heading Tier", main_tier.fillna("Genre/form"))
    if "Total Loans" in sd.columns:
        sd = sd.sort_values(["Total Loans", "Heading"], ascending=[False, True])
    sd = sd.reset_index(drop=True)
    sd.insert(0, "Rank", np.arange(1, len(sd) + 1))

    gt = base["genre"]
    if not gt.empty:
        gt = gt.copy()
        gt.insert(0, "Passes Core Tests", np.where(
            _passes(gt, s["core_min"], s["core_cv"], s["core_trend"], n), "Yes", "No"))
        gt = gt[gt["Years Used"] >= 1].sort_values(
            ["Passes Core Tests", "Avg Loans / Yr"], ascending=[False, False])
    return ht, sd, gt


def retention_sensitivity(base, s=None):
    """How many head terms reach Core under each preset (and Core+Supporting)."""
    s = {**RETENTION_DEFAULTS, **(s or {})}
    n = len(base["years"])
    ht = base["head_terms"]
    rows = []
    for name, (m, cv, tr) in RETENTION_PRESETS.items():
        rows.append({"Setting": name, "Min Loans in Weakest Year": m,
                     "Max CV": cv, "Min Share Trend (%/yr)": tr,
                     "Head Terms Passing": int(_passes(ht, m, cv, tr, n).sum())})
    rows.append({"Setting": "Current Core", "Min Loans in Weakest Year": s["core_min"],
                 "Max CV": s["core_cv"], "Min Share Trend (%/yr)": s["core_trend"],
                 "Head Terms Passing": int(_passes(ht, s["core_min"], s["core_cv"],
                                                   s["core_trend"], n).sum())})
    return pd.DataFrame(rows)


def retention_by_discipline(ht):
    """Share of topical head-term loans vs. share of Core terms, by discipline."""
    loans = ht.groupby("Discipline")["Total Loans"].sum()
    core = ht[ht["Tier"] == "Core"].groupby("Discipline").size()
    out = pd.DataFrame({"Share of Loans (%)": loans / loans.sum() * 100,
                        "Core Terms": core}).reindex(DISCIPLINE_ORDER).fillna(0)
    out["Share of Core Terms (%)"] = (out["Core Terms"] / max(out["Core Terms"].sum(), 1)
                                      * 100)
    out["Core Terms"] = out["Core Terms"].astype(int)
    return out.round(1).reset_index().rename(columns={"index": "Discipline"})


def retention_workbook(ht, sub, gt, years, s=None):
    """
    The criteria as an .xlsx (bytes). The Tier, Umbrella and test columns are
    live formulas pointing at the Settings sheet, so a committee can change a
    threshold in Excel and watch the tiers update.
    """
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Font, PatternFill
    from openpyxl.utils import get_column_letter as L

    s = {**RETENTION_DEFAULTS, **(s or {})}
    F = Font(name="Arial", size=10)
    FB = Font(name="Arial", size=10, bold=True)
    HF = Font(name="Arial", size=10, bold=True, color="FFFFFF")
    HFILL = PatternFill("solid", fgColor="13312A")
    YEL = PatternFill("solid", fgColor="FFFF00")
    BLUE = Font(name="Arial", size=10, color="0000FF")
    ny = len(years)

    def header(ws, cols, widths):
        ws.append(cols)
        for c in ws[1]:
            c.font, c.fill = HF, HFILL
            c.alignment = Alignment(wrap_text=True, vertical="center")
        for i, w in enumerate(widths, 1):
            ws.column_dimensions[L(i)].width = w

    wb = Workbook()
    st_ = wb.active
    st_.title = "Settings"
    settings = [
        ("Core: minimum loans in weakest year", s["core_min"], "Test 2"),
        ("Core: maximum CV", s["core_cv"],
         "Test 3. Std. deviation ÷ mean of yearly loans, rounded to 2 places"),
        ("Core: minimum share trend (%/yr)", s["core_trend"],
         "Test 4. Yearly change in share of all circulation"),
        ("Supporting: minimum loans in weakest year", s["sup_min"], ""),
        ("Supporting: maximum CV", s["sup_cv"], ""),
        ("Supporting: minimum share trend (%/yr)", s["sup_trend"], ""),
        ("Umbrella flag: minimum distinct headings", s["umbrella"],
         "Head terms this broad are applied by subdivision"),
        ("Subdivided headings: minimum loans in weakest year", s["sub_min"],
         "Steady-use floor for subdivided headings"),
    ]
    st_.append(["Retention criteria settings"])
    st_.append(["Edit the yellow cells; Tier and test columns recalculate."])
    st_.append([])
    st_.append(["Setting", "Value", "Meaning"])
    for r in settings:
        st_.append(list(r))
    st_.append([])
    notes = [
        f"Window: {years[0]} to {years[-1]} ({ny} fiscal years).",
        "Loans count each record once per head term (or once per heading on the "
        "Umbrella sheet).",
        "Share trend is a linear fit through each term's yearly share of all loans, "
        "as % of its mean share per year. It is computed by the tool, not a formula.",
        "Topical terms only on 'Head terms'. Genre/form terms have their own sheet; "
        "film and video terms are excluded.",
        "Source: Collection Trend Analysis tool (analysis_dashboard.py), "
        "Retention Criteria.",
    ]
    st_.append(["Notes"])
    for t in notes:
        st_.append([t])
    for row in st_.iter_rows():
        for c in row:
            c.font = F
    st_["A1"].font = Font(name="Arial", size=14, bold=True)
    st_.cell(5 + len(settings) + 1, 1).font = FB
    for c in st_[4]:
        c.font, c.fill = HF, HFILL
    for r in range(5, 5 + len(settings)):
        st_.cell(r, 2).fill, st_.cell(r, 2).font = YEL, BLUE
    for col, w in zip("ABC", (44, 10, 64)):
        st_.column_dimensions[col].width = w
    CM, CC, CT, SM, SC, STR, UM, SB = [f"Settings!$B${r}" for r in range(5, 13)]

    first, last = L(5), L(4 + ny)           # yearly loan columns on Head terms
    c_used, c_low, c_avg, c_cv, c_tr, c_hd = (L(5 + ny + i) for i in range(6))
    w = wb.create_sheet("Head terms")
    header(w, ["Tier", "Head term", "Discipline", "Umbrella", *years, "Years used",
               "Lowest year", "Avg / yr", "CV", "Share trend (%/yr)",
               "Distinct headings", "Titles"],
           [16, 40, 26, 11] + [10] * ny + [9, 9, 9, 7, 12, 10, 8])
    for i, r in enumerate(ht.itertuples(index=False), start=2):
        rng = f"{first}{i}:{last}{i}"
        tr = r[ht.columns.get_loc("Share Trend (%/yr)")]
        w.append([
            f'=IF({c_used}{i}<{ny},"Not a criterion",'
            f'IF(AND({c_low}{i}>={CM},{c_cv}{i}<={CC},{c_tr}{i}>={CT}),"Core",'
            f'IF(AND({c_low}{i}>={SM},{c_cv}{i}<={SC},{c_tr}{i}>={STR}),'
            f'"Supporting","Review")))',
            r[ht.columns.get_loc("Head term")], r[ht.columns.get_loc("Discipline")],
            f'=IF({c_hd}{i}>={UM},"Umbrella","")',
            *[int(r[ht.columns.get_loc(y)]) for y in years],
            f'=COUNTIF({rng},">0")', f"=MIN({rng})", f"=AVERAGE({rng})",
            f'=IF({c_avg}{i}>0,ROUND(STDEVP({rng})/{c_avg}{i},2),"")',
            None if pd.isna(tr) else float(tr),
            int(r[ht.columns.get_loc("Distinct Headings")]),
            int(r[ht.columns.get_loc("Titles")]),
        ])
    nrow = len(ht) + 1
    for row in w.iter_rows(min_row=2, max_row=nrow):
        for c in row:
            c.font = F
    for i in range(2, nrow + 1):
        w[f"{c_avg}{i}"].number_format = "0.0"
        w[f"{c_cv}{i}"].number_format = "0.00"
        w[f"{c_tr}{i}"].number_format = "0.0"
    w.freeze_panes = "C2"
    w.auto_filter.ref = f"A1:{L(w.max_column)}{nrow}"

    def metric_sheet(name, label_cols, frame, widths, flag=None):
        ws = wb.create_sheet(name)
        k = len(label_cols)
        a, b = L(k + 1), L(k + ny)
        lo, av, cv = L(k + ny + 1), L(k + ny + 2), L(k + ny + 3)
        header(ws, [*label_cols, *years, "Lowest year", "Avg / yr", "CV",
                    "Share trend (%/yr)"], widths + [10] * ny + [9, 9, 7, 12])
        for i, (_, r) in enumerate(frame.iterrows(), start=2):
            rng = f"{a}{i}:{b}{i}"
            labels = [r.get(c) for c in label_cols]   # flag column is filled below
            if flag:
                labels[0] = flag(i, lo, cv, L(k + ny + 4))
            ws.append([*labels, *[int(r[y]) for y in years],
                       f"=MIN({rng})", f"=AVERAGE({rng})",
                       f'=IF({av}{i}>0,ROUND(STDEVP({rng})/{av}{i},2),"")',
                       None if pd.isna(r["Share Trend (%/yr)"])
                       else float(r["Share Trend (%/yr)"])])
            ws[f"{av}{i}"].number_format = "0.0"
            ws[f"{cv}{i}"].number_format = "0.00"
        for row in ws.iter_rows(min_row=2):
            for c in row:
                c.font = F
        ws.freeze_panes = L(k + 1) + "2"
        return ws

    # Steady Use is a formula: loans every year, weakest year >= the
    # subdivided floor, and the Core CV and trend limits. Coverage reflects
    # the tiers when exported.
    k = 5
    yr = f"{L(k + 1)}{{i}}:{L(k + ny)}{{i}}"
    u = metric_sheet("Subdivided headings",
                     ["Steady Use", "Coverage", "Rank", "Main heading", "Heading"],
                     sub, [10, 26, 6, 28, 62],
                     flag=lambda i, lo, cv, tr:
                     f'=IF(AND(COUNTIF({yr.format(i=i)},">0")={ny},{lo}{i}>={SB},'
                     f'{cv}{i}<={CC},{tr}{i}>={CT}),"Yes","No")')
    u.auto_filter.ref = f"A1:{L(u.max_column)}{len(sub) + 1}"
    if not gt.empty:
        g = gt[gt["Years Used"] >= ny]
        metric_sheet("Genre-form terms", ["Passes Core Tests", "Genre/form term"], g,
                     [12, 40],
                     flag=lambda i, lo, cv, tr:
                     f'=IF(AND({lo}{i}>={CM},{cv}{i}<={CC},{tr}{i}>={CT}),"Yes","No")')
    u.cell(len(sub) + 3, 1,
           "Coverage: 'Criterion (umbrella)' = main heading is Core but too broad to "
           "protect whole, so this heading is the criterion; 'Covered by Core main "
           "heading' = already protected; 'Adds protection' = main heading isn't Core, "
           "so this heading adds steady use the main-heading list would miss. "
           "Coverage reflects the settings when exported.").font = F

    buf = io.BytesIO()
    wb.save(buf)
    return buf.getvalue()


def run_retention_analysis(df, outdir, years=None):
    """
    CLI: score subject terms for retention over complete fiscal years and
    write CSVs plus a workbook with live tier formulas.
    """
    print("\n== Retention criteria ==")
    value_col = "Loans (In House + Not In House)"
    all_years = sorted(df["Loan Fiscal Year"].dropna().unique().tolist())
    partial = detect_partial_years(df)
    years = years or [y for y in all_years if y not in partial]
    if partial:
        print(f"  Excluding partial year(s): {', '.join(partial)}")
    if len(years) < 3:
        print("  (needs at least 3 complete fiscal years; skipped)")
        return None
    long = retention_long(df)
    base = retention_base(long, df, years, value_col)
    ht, sub, gt = assign_retention_tiers(base)
    counts = ht["Tier"].value_counts().reindex(TIER_ORDER, fill_value=0)
    print("  " + " · ".join(f"{t}: {n:,}" for t, n in counts.items()))
    cov = sub["Coverage"].value_counts().reindex(SUBDIVIDED_COVERAGE, fill_value=0)
    print("  Steady subdivided headings: "
          + " · ".join(f"{c}: {n:,}" for c, n in cov.items()))
    for name, frame in [("retention_head_terms.csv", ht),
                        ("retention_subdivided_headings.csv", sub),
                        ("retention_genre_form_terms.csv", gt),
                        ("retention_sensitivity.csv", retention_sensitivity(base))]:
        path = os.path.join(outdir, name)
        frame.to_csv(path, index=False)
        print(f"  -> {path}")
    path = os.path.join(outdir, "subject_retention_criteria.xlsx")
    with open(path, "wb") as fh:
        fh.write(retention_workbook(ht, sub, gt, years))
    print(f"  -> {path}")
    return ht


def run_geographic_analysis(df, outdir, top_up=12, top_down=12,
                            min_baseline_loans=20):
    """
    Extract geographic mentions from every subject field, aggregate loans per
    geographic entity per FY, and chart the movement.

    Produces:
      - geographic_term_shifts_<window>.csv (per-place detail)
      - geographic_region_shifts_<window>.csv (continent-level roll-up)
      - geographic_shifts_overall.png (top risers + decliners across all places)
      - geographic_shifts_us_states.png (US states only, if enough movement)
      - geographic_shifts_regions.png (continent-level roll-up chart)
    """
    print("\n== Geographic trends analysis ==")

    df = df.copy()
    df["_row"] = np.arange(len(df))
    df["Geographies"] = df["Subjects"].apply(parse_geographic_terms)
    exploded = df.explode("Geographies").rename(
        columns={"Geographies": "Geography"}
    )
    exploded = exploded[exploded["Geography"].notna() & (exploded["Geography"] != "")]

    if exploded.empty:
        print("  [skip] no geographic terms detected")
        return None

    # Attach continent-level bucket for each geography
    exploded["Region"] = exploded["Geography"].apply(_classify_geography_region)

    # -- Per-place shift table -------------------------------------------
    geo_df = pivot_by_year(exploded, "Geography")
    place_regions = (
        exploded[["Geography", "Region"]].drop_duplicates()
        .set_index("Geography")["Region"]
    )
    geo_df["Region"] = geo_df["Geography"].map(place_regions)
    geo_df = geo_df[
        ["Region", "Geography", *FY_COLS,
         "Mean Annual Loans", "Trend Slope (loans/yr)", "Trend R^2",
         "Cumulative % Change (trend)", "Endpoint % Change",
         "Absolute Change"]
    ]
    geo_csv = os.path.join(outdir, "geographic_term_shifts.csv")
    geo_df.sort_values("Trend Slope (loans/yr)",
                       ascending=False).to_csv(geo_csv, index=False)
    print(f"  -> {geo_csv}")

    # -- Continent-level roll-up ----------------------------------------
    # One count per record per region: a book about Louisiana and New Orleans
    # adds its loans to "United States" once, not once per place it mentions.
    region_df = pivot_by_year(exploded.drop_duplicates(["_row", "Region"]), "Region")
    region_df = region_df[
        ["Region", *FY_COLS,
         "Mean Annual Loans", "Trend Slope (loans/yr)", "Trend R^2",
         "Cumulative % Change (trend)", "Endpoint % Change",
         "Absolute Change"]
    ]
    region_csv = os.path.join(outdir, "geographic_region_shifts.csv")
    region_df.sort_values("Cumulative % Change (trend)",
                          ascending=False).to_csv(region_csv, index=False)
    print(f"  -> {region_csv}")

    # -- Charts ---------------------------------------------------------
    plot_risers_and_decliners(
        geo_df, "Geography", "Cumulative % Change (trend)",
        f"Geographic Mentions \u2014 Biggest Cumulative Risers & Decliners (Overall)\n"
        f"(top {top_up} up + top {top_down} down | trend across all FYs | "
        f"min {min_baseline_loans} loans in {FIRST_FY})",
        os.path.join(outdir, "geographic_shifts_overall.png"),
        min_baseline_col=FIRST_FY, min_baseline=min_baseline_loans,
        top_up=top_up, top_down=top_down,
    )

    # US states only (helpful for regional/state-collection conversations)
    us_only = geo_df[geo_df["Region"] == "United States"]
    if not us_only.empty:
        plot_risers_and_decliners(
            us_only, "Geography", "Cumulative % Change (trend)",
            f"Geographic Mentions \u2014 US States/Regions Only\n"
            f"(top {top_up} up + top {top_down} down | trend across all FYs | "
            f"min {max(10, min_baseline_loans // 2)} loans in {FIRST_FY})",
            os.path.join(outdir, "geographic_shifts_us.png"),
            min_baseline_col=FIRST_FY,
            min_baseline=max(10, min_baseline_loans // 2),
            top_up=top_up, top_down=top_down,
        )

    # Continent-level chart — shows all regions since there are only ~7
    plot_change_chart(
        region_df, "Region", "Cumulative % Change (trend)",
        f"Geographic Mentions by Region \u2014 Cumulative Trend\n"
        f"(all regions | across {FIRST_FY}\u2013{LAST_FY})",
        os.path.join(outdir, "geographic_shifts_regions.png"),
    )

    return geo_df


def run_name_variant_report(df, outdir):
    """
    Write the two audit tables behind the subject and geographic numbers:
      name_variant_merges_*.csv        forms that were counted together
      possible_heading_variants_*.csv  possible variants that were NOT merged
    """
    print("\n== Name variants ==")
    merged = name_variant_report(df)
    path = os.path.join(outdir, "name_variant_merges.csv")
    merged.to_csv(path, index=False)
    print(f"  {len(merged):,} variant form(s) counted together -> {path}")

    possible = possible_heading_variants(df)
    path = os.path.join(outdir, "possible_heading_variants.csv")
    possible.to_csv(path, index=False)
    print(f"  {len(possible):,} possible variant(s) flagged for review -> {path}")
    return merged, possible


def run_weeding_candidates(df, outdir,
                           recent_years=None,
                           early_years=None,
                           strong_early_threshold=10,
                           medium_early_threshold=5,
                           weak_early_threshold=3,
                           protect_recent_pub_years=5):
    """
    Without a full holdings file, weeding signals are derived from usage decay:
    titles that had loans in the early window but zero loans in the recent window
    are candidates for review.

    early_years / recent_years default to the first and second halves of the
    detected FY_COLS. For a 4-year window this gives (first 2 FYs, last 2 FYs);
    for odd-numbered windows the later half gets the extra year.

    Two refinements over a flat threshold:

      1. Tiered by early demand.  'Strong' = had substantial early use, then went
         silent. 'Medium' and 'Weak' scale down. Liaisons can start with the
         strong list and only dig further if needed.

      2. Publication-year gate.  Titles published within the last N years are
         excluded even if usage looks like decay — new items need shelf time
         before their circulation history is meaningful.
    """
    print("\n== Weeding candidates ==")

    if early_years is None or recent_years is None:
        if len(FY_COLS) < 2:
            raise ValueError("Weeding needs at least 2 fiscal years in FY_COLS")
        mid = len(FY_COLS) // 2
        early_years = tuple(FY_COLS[:mid])
        recent_years = tuple(FY_COLS[mid:])
        print(f"  Early window: {list(early_years)}")
        print(f"  Recent window: {list(recent_years)}")

    # Aggregate title-level usage per FY
    title_yr = (
        df.groupby(["Title", "Author", "Publication Year", "Call Number",
                    "LC_Subclass", "Discipline", "Loan Fiscal Year"])
          ["Loans (In House + Not In House)"].sum()
          .unstack(fill_value=0)
    )
    for fy in FY_COLS:
        if fy not in title_yr.columns:
            title_yr[fy] = 0
    title_yr["Early Loans"] = title_yr[list(early_years)].sum(axis=1)
    title_yr["Recent Loans"] = title_yr[list(recent_years)].sum(axis=1)
    title_yr["Total Loans"] = title_yr[FY_COLS].sum(axis=1)
    title_yr = title_yr.reset_index()

    # Publication-year gate: parse loosely, exclude anything newer than the cutoff
    pub_year_num = pd.to_numeric(title_yr["Publication Year"], errors="coerce")
    from datetime import date
    cutoff_year = date.today().year - protect_recent_pub_years
    protected_mask = pub_year_num >= cutoff_year

    # Base decay signal
    decay = (title_yr["Early Loans"] >= weak_early_threshold) & (title_yr["Recent Loans"] == 0)

    # Assign tier: Strong > Medium > Weak (mutually exclusive)
    def assign_tier(row):
        if row["Recent Loans"] != 0:
            return None
        if row["Early Loans"] >= strong_early_threshold:
            return "Strong"
        if row["Early Loans"] >= medium_early_threshold:
            return "Medium"
        if row["Early Loans"] >= weak_early_threshold:
            return "Weak"
        return None

    title_yr["Weeding Tier"] = title_yr.apply(assign_tier, axis=1)
    title_yr.loc[protected_mask, "Weeding Tier"] = None  # protected new pubs

    candidates = title_yr[title_yr["Weeding Tier"].notna()].copy()

    tier_order = pd.CategoricalDtype(["Strong", "Medium", "Weak"], ordered=True)
    candidates["Weeding Tier"] = candidates["Weeding Tier"].astype(tier_order)
    candidates = candidates.sort_values(
        ["Weeding Tier", "Early Loans"], ascending=[True, False]
    )
    candidates = candidates[
        ["Weeding Tier", "Discipline", "LC_Subclass", "Title", "Author",
         "Publication Year", "Call Number",
         *FY_COLS, "Early Loans", "Recent Loans", "Total Loans"]
    ]

    out = os.path.join(outdir, "weeding_candidates.csv")
    candidates.to_csv(out, index=False)

    tier_counts = candidates["Weeding Tier"].value_counts().reindex(
        ["Strong", "Medium", "Weak"], fill_value=0
    )
    protected_count = int(protected_mask.sum())
    print(f"  -> {out}")
    print(f"     Strong: {tier_counts['Strong']}  "
          f"Medium: {tier_counts['Medium']}  "
          f"Weak: {tier_counts['Weak']}  "
          f"(pub-year protected: {protected_count} titles pub >= {cutoff_year})")

    # Subclass roll-up with per-tier counts
    if not candidates.empty:
        subclass_roll = (
            candidates.groupby(["Discipline", "LC_Subclass", "Weeding Tier"],
                               observed=True)
            .size().unstack(fill_value=0)
        )
        for tier in ("Strong", "Medium", "Weak"):
            if tier not in subclass_roll.columns:
                subclass_roll[tier] = 0
        subclass_roll = subclass_roll[["Strong", "Medium", "Weak"]]
        subclass_roll["Total"] = subclass_roll.sum(axis=1)
        subclass_roll = (
            subclass_roll.reset_index()
            .sort_values(["Strong", "Total"], ascending=[False, False])
        )
        roll_out = os.path.join(outdir, "weeding_candidates_by_subclass.csv")
        subclass_roll.to_csv(roll_out, index=False)
        print(f"  -> {roll_out}")

    return candidates


def run_ebook_candidates(df, outdir, top_n=25):
    """
    E-book targets: titles with high total demand across the window, prioritized when
    demand is *sustained* (loans in 3+ fiscal years) or *rising* (recent > early).
    """
    print("\n== E-book purchase candidates ==")

    title_yr = (
        df.groupby(["Title", "Author", "Call Number", "LC_Subclass",
                    "Discipline", "Loan Fiscal Year"])
          ["Loans (In House + Not In House)"].sum()
          .unstack(fill_value=0)
    )
    for fy in FY_COLS:
        if fy not in title_yr.columns:
            title_yr[fy] = 0
    title_yr["Total Loans"] = title_yr[FY_COLS].sum(axis=1)
    title_yr["Active Years"] = (title_yr[FY_COLS] > 0).sum(axis=1)
    title_yr["Early Loans"] = title_yr[[FY_COLS[0], FY_COLS[1]]].sum(axis=1)
    title_yr["Recent Loans"] = title_yr[[FY_COLS[-2], FY_COLS[-1]]].sum(axis=1)

    def rationale(row):
        rising = row["Recent Loans"] > row["Early Loans"]
        sustained = row["Active Years"] >= 3
        if rising and sustained:
            return ("Sustained, rising demand — priority e-book candidate; "
                    "digital license unlocks multi-user simultaneous access.")
        if sustained:
            return ("Consistent multi-year demand — strong e-book candidate to "
                    "reduce shelf wear and support remote access.")
        if rising:
            return ("Recent demand spike — e-book license would meet current "
                    "course/research pressure quickly.")
        return ("High historical volume — evaluate whether digital access would "
                "better serve current use.")

    ranked = title_yr.sort_values("Total Loans", ascending=False).head(top_n).reset_index()
    ranked["Strategic Case for E-Book Acquisition"] = ranked.apply(rationale, axis=1)
    ranked = ranked[
        ["Title", "Author", "Call Number", "Discipline", *FY_COLS,
         "Early Loans", "Recent Loans", "Active Years", "Total Loans",
         "Strategic Case for E-Book Acquisition"]
    ]
    out = os.path.join(outdir, "ebook_purchase_candidates.csv")
    ranked.to_csv(out, index=False)
    print(f"  -> {out}  ({len(ranked)} titles)")
    return ranked


def run_holdings_weeding(df_circ, holdings_path, outdir):
    """
    Classic weeding analysis (from the original script) — requires a separate
    holdings file. Matches holdings to circulation on normalized title, then
    flags LC subclasses with the highest share of items that never circulated
    across the whole window.

    Expected holdings columns: 'Title (Normalized)' and 'Call Number'.
    """
    print("\n== Weeding analysis (holdings + circulation) ==")

    try:
        df_holdings = pd.read_csv(holdings_path)
    except FileNotFoundError:
        print(f"  [skip] holdings file not found: {holdings_path}")
        return None

    required = {"Call Number"}
    title_col = "Title (Normalized)" if "Title (Normalized)" in df_holdings.columns else "Title"
    required.add(title_col)
    missing = required - set(df_holdings.columns)
    if missing:
        print(f"  [skip] holdings file missing columns: {missing}")
        return None

    df_holdings["LC_Subclass"] = df_holdings["Call Number"].apply(get_subclass)
    df_holdings["Discipline"] = df_holdings["LC_Subclass"].apply(categorize_discipline)
    df_holdings["title_key"] = df_holdings[title_col].apply(normalize_title)

    # Sum loans across the whole window per title
    circ_loans = df_circ.copy()
    circ_loans["title_key"] = circ_loans["Title"].apply(normalize_title)
    per_title = (
        circ_loans.groupby("title_key")["Loans (In House + Not In House)"]
        .sum()
        .reset_index()
    )

    merged = pd.merge(df_holdings, per_title, on="title_key", how="left")
    merged["Loans (In House + Not In House)"] = (
        merged["Loans (In House + Not In House)"].fillna(0)
    )

    # Subclass-level uncirculated stats
    stats = merged.groupby(["Discipline", "LC_Subclass"]).agg(
        Total_Holdings=("title_key", "count"),
        Uncirculated_Holdings=(
            "Loans (In House + Not In House)", lambda x: (x == 0).sum()
        ),
    ).reset_index()
    stats["Percent_Uncirculated"] = (
        stats["Uncirculated_Holdings"] / stats["Total_Holdings"] * 100
    )
    stats["Description"] = stats["LC_Subclass"].map(
        lambda s: LC_SUBCLASS_DESC.get(s, f"{s} - Subclass {s}")
    )

    top = (
        stats[stats["Total_Holdings"] >= 150]
        .sort_values("Percent_Uncirculated", ascending=False)
        .head(15)
        .copy()
    )
    export = top[
        ["Discipline", "LC_Subclass", "Description",
         "Total_Holdings", "Uncirculated_Holdings", "Percent_Uncirculated"]
    ].copy()
    export["Percent_Uncirculated"] = export["Percent_Uncirculated"].round(2)
    out_csv = os.path.join(outdir, "potential_weeding_areas.csv")
    export.to_csv(out_csv, index=False)
    print(f"  -> {out_csv}")

    # Chart
    if not top.empty:
        fig, ax = plt.subplots(figsize=(11, 8))
        colors = [NEG_COLOR] * len(top)
        bars = ax.barh(top["Description"], top["Percent_Uncirculated"],
                       color=colors, height=0.7)
        ax.axvline(50, color="gray", linestyle=":", alpha=0.6)
        ax.axvline(70, color="#333333", linestyle="--", alpha=0.8,
                   label="High-Priority Weeding (70% Uncirculated)")
        for bar in bars:
            w = bar.get_width()
            ax.text(w + 1.0, bar.get_y() + bar.get_height() / 2,
                    f"{w:.1f}%", va="center", ha="left",
                    fontsize=9.5, fontweight="semibold")

        ax.set_title(
            "Potential Weeding Areas: LC Subclasses with the Highest Rates of\n"
            f"Uncirculated Holdings (Min. 150 Holdings | 0 Loans "
            f"{FIRST_SHORT}\u2013{LAST_SHORT})",
            fontsize=13, fontweight="bold", pad=20,
        )
        ax.set_xlabel(
            f"% of Holdings with Zero Recorded Loans ({len(FY_COLS)}-Year Window)",
            fontsize=11, labelpad=10,
        )
        ax.set_xlim(0, 100)
        ax.invert_yaxis()
        ax.legend(loc="lower right", framealpha=0.9)
        ax.grid(axis="x", linestyle=":", alpha=0.5)
        for spine in ("top", "right"):
            ax.spines[spine].set_visible(False)
        plt.tight_layout()
        chart_out = os.path.join(outdir, "weeding_analysis.png")
        plt.savefig(chart_out, dpi=180, bbox_inches="tight")
        plt.close()
        print(f"  -> {chart_out}")

    # Also emit the full subclass-level stats for review
    full_out = os.path.join(outdir, "uncirculated_by_subclass.csv")
    stats.sort_values(
        ["Discipline", "Percent_Uncirculated"], ascending=[True, False]
    ).to_csv(full_out, index=False)
    print(f"  -> {full_out}")

    return export


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def cli_main():
    parser = argparse.ArgumentParser(
        description=CLI_DESCRIPTION,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", "-i", default=DEFAULT_INPUT,
                        help=f"Path to the physical-usage CSV (default: {DEFAULT_INPUT})")
    parser.add_argument("--holdings", "-H", default=None,
                        help="Optional path to a holdings CSV with columns "
                             "'Title (Normalized)' (or 'Title') and 'Call Number'. "
                             "When provided, enables the classic uncirculated-holdings "
                             "weeding analysis in addition to the usage-decay weeding.")
    parser.add_argument("--retention", action="store_true",
                        help="Also score subject terms as retention criteria "
                             "(complete fiscal years only) and write "
                             "subject_retention_criteria.xlsx plus CSVs.")
    parser.add_argument("--outdir", "-o", default=DEFAULT_OUTDIR,
                        help=f"Directory for outputs (default: {DEFAULT_OUTDIR})")
    args = parser.parse_args()

    os.makedirs(args.outdir, exist_ok=True)

    try:
        df = load_data(args.input)
    except FileNotFoundError:
        print(f"ERROR: input file not found: {args.input}", file=sys.stderr)
        sys.exit(1)

    run_lc_analysis(df, args.outdir)
    run_subject_analysis(df, args.outdir)
    run_component_analysis(df, args.outdir)
    run_geographic_analysis(df, args.outdir)
    run_name_variant_report(df, args.outdir)
    run_weeding_candidates(df, args.outdir)
    if args.holdings:
        run_holdings_weeding(df, args.holdings, args.outdir)
    else:
        print("\n[info] No --holdings file supplied; skipping uncirculated-holdings "
              "weeding analysis. Pass --holdings PATH to enable it.")
    run_ebook_candidates(df, args.outdir)
    if args.retention:
        run_retention_analysis(df, args.outdir)

    print(f"\nDone. All outputs written to: {args.outdir}/")



# ===========================================================================
# 2. DASHBOARD HELPERS
# ===========================================================================

LOANS = "Loans (In House + Not In House)"
RAW_TREND_COL = "Cumulative % Change (trend)"


def trend_cols() -> list:
    """Metric columns every trend table carries, in display order."""
    return ["Mean Annual Loans", "Trend Slope (loans/yr)", "Trend R^2",
            CONFIDENCE_COL, RAW_TREND_COL, REL_TREND_COL,
            "Endpoint % Change", "Absolute Change"]


def _first_fy() -> str:
    """Current FY_COLS[0], or empty string if no data loaded yet."""
    return FY_COLS[0] if FY_COLS else ""


def _last_fy() -> str:
    return FY_COLS[-1] if FY_COLS else ""


def _fy_label() -> str:
    """'FY-2023 → FY-2026' for headers, or empty string before load."""
    if not FY_COLS:
        return ""
    if len(FY_COLS) == 1:
        return FY_COLS[0]
    return f"{FY_COLS[0]} \u2192 {FY_COLS[-1]}"


# ---------------------------------------------------------------------------
# Streamlit page config + styling
# ---------------------------------------------------------------------------


NEUTRAL_COLOR = "#8A8A8A"

# ---------------------------------------------------------------------------
# LC subclass captions
# ---------------------------------------------------------------------------
# Transcribed from the Library of Congress Classification Outline
# (https://www.loc.gov/catdir/cpso/lcco/), one entry per subclass across all
# 21 classes. This is a FALLBACK only: whatever the engine's
# LC_SUBCLASS_DESC already defines wins, so local caption choices are never
# overridden. Its job is to stop unfamiliar subclasses from rendering as
# "XX - Subclass XX" in the charts.
#
# Two caveats worth knowing before you read a K caption literally:
#   * K's KJ-KKZ and KL-KWX spans are labeled at the grouped span level the
#     LOC outline uses ("Law of Europe", "Law of Asia and Eurasia, Africa,
#     Pacific Area, and Antarctica") rather than per-country. Fine for
#     grouping, too coarse for a law-collection review.
#   * E and F have no subclasses in LCC; the entries below are class-level
#     captions so E/F call numbers still get a readable label.
LCC_SUBCLASS_OUTLINE: dict[str, str] = {
    # Class A — General Works
    "AC": "Collections. Series. Collected works",
    "AE": "Encyclopedias",
    "AG": "Dictionaries and other general reference works",
    "AI": "Indexes",
    "AM": "Museums. Collectors and collecting",
    "AN": "Newspapers",
    "AP": "Periodicals",
    "AS": "Academies and learned societies",
    "AY": "Yearbooks. Almanacs. Directories",
    "AZ": "History of scholarship and learning. The humanities",
    # Class B — Philosophy. Psychology. Religion
    "B": "Philosophy (General)",
    "BC": "Logic",
    "BD": "Speculative philosophy",
    "BF": "Psychology",
    "BH": "Aesthetics",
    "BJ": "Ethics",
    "BL": "Religions. Mythology. Rationalism",
    "BM": "Judaism",
    "BP": "Islam. Bahai Faith. Theosophy, etc.",
    "BQ": "Buddhism",
    "BR": "Christianity",
    "BS": "The Bible",
    "BT": "Doctrinal Theology",
    "BV": "Practical Theology",
    "BX": "Christian Denominations",
    # Class C — Auxiliary Sciences of History
    "C": "Auxiliary Sciences of History (General)",
    "CB": "History of Civilization",
    "CC": "Archaeology",
    "CD": "Diplomatics. Archives. Seals",
    "CE": "Technical Chronology. Calendar",
    "CJ": "Numismatics",
    "CN": "Inscriptions. Epigraphy",
    "CR": "Heraldry",
    "CS": "Genealogy",
    "CT": "Biography",
    # Class D — World History
    "D": "History (General)",
    "DA": "Great Britain",
    "DAW": "Central Europe",
    "DB": "Austria. Liechtenstein. Hungary. Czechoslovakia",
    "DC": "France. Andorra. Monaco",
    "DD": "Germany",
    "DE": "Greco-Roman World",
    "DF": "Greece",
    "DG": "Italy. Malta",
    "DH": "Low Countries. Benelux Countries",
    "DJ": "Netherlands (Holland)",
    "DJK": "Eastern Europe (General)",
    "DK": "Russia. Soviet Union. Former Soviet Republics. Poland",
    "DL": "Northern Europe. Scandinavia",
    "DP": "Spain. Portugal",
    "DQ": "Switzerland",
    "DR": "Balkan Peninsula",
    "DS": "Asia",
    "DT": "Africa",
    "DU": "Oceania (South Seas)",
    "DX": "Romanies",
    # Classes E-F — History of the Americas (no subclasses)
    "E": "History of the Americas (General). United States (General)",
    "F": "United States local history. Americas outside the United States",
    # Class G — Geography. Anthropology. Recreation
    "G": "Geography (General). Atlases. Maps",
    "GA": "Mathematical geography. Cartography",
    "GB": "Physical geography",
    "GC": "Oceanography",
    "GE": "Environmental sciences",
    "GF": "Human ecology. Anthropogeography",
    "GN": "Anthropology",
    "GR": "Folklore",
    "GT": "Manners and customs (General)",
    "GV": "Recreation. Leisure",
    # Class H — Social Sciences
    "H": "Social sciences (General)",
    "HA": "Statistics",
    "HB": "Economic theory. Demography",
    "HC": "Economic history and conditions",
    "HD": "Industries. Land use. Labor",
    "HE": "Transportation and communications",
    "HF": "Commerce",
    "HG": "Finance",
    "HJ": "Public finance",
    "HM": "Sociology (General)",
    "HN": "Social history and conditions. Social problems. Social reform",
    "HQ": "The family. Marriage. Women",
    "HS": "Societies: secret, benevolent, etc.",
    "HT": "Communities. Classes. Races",
    "HV": "Social pathology. Social and public welfare. Criminology",
    "HX": "Socialism. Communism. Anarchism",
    # Class J — Political Science
    "J": "General legislative and executive papers",
    "JA": "Political science (General)",
    "JC": "Political theory",
    "JF": "Political institutions and public administration",
    "JJ": "Political institutions and public administration (North America)",
    "JK": "Political institutions and public administration (United States)",
    "JL": "Political institutions and public administration (Canada, Latin America, etc.)",
    "JN": "Political institutions and public administration (Europe)",
    "JQ": "Political institutions and public administration (Asia, Africa, Australia, Pacific Area, etc.)",
    "JS": "Local government. Municipal government",
    "JV": "Colonies and colonization. Emigration and immigration. International migration",
    "JZ": "International relations",
    # Class K — Law
    "K": "Law in general. Comparative and uniform law. Jurisprudence",
    "KB": "Religious law in general. Comparative religious law. Jurisprudence",
    "KBM": "Jewish law",
    "KBP": "Islamic law",
    "KBR": "History of canon law",
    "KBU": "Law of the Roman Catholic Church. The Holy See",
    "KD": "Law of the United Kingdom and Ireland",
    "KDC": "Law of Scotland",
    "KDE": "Law of Northern Ireland",
    "KDG": "Law of the Isle of Man. Channel Islands",
    "KDK": "Law of Ireland (Eire)",
    "KDZ": "Law of America. North America",
    "KE": "Law of Canada",
    "KF": "Law of the United States",
    "KG": "Law of Latin America, Mexico, Central America, West Indies, Caribbean area",
    "KH": "Law of South America",
    "KJ": "Law of Europe",
    "KJV": "Law of France",
    "KK": "Law of Germany",
    "KKC": "Law of Germany",
    "KL": "Law of Asia and Eurasia, Africa, Pacific Area, and Antarctica",
    "KM": "Law of Asia and Eurasia, Africa, Pacific Area, and Antarctica",
    "KN": "Law of Asia and Eurasia, Africa, Pacific Area, and Antarctica",
    "KP": "Law of Asia and Eurasia, Africa, Pacific Area, and Antarctica",
    "KQ": "Law of Asia and Eurasia, Africa, Pacific Area, and Antarctica",
    "KR": "Law of Asia and Eurasia, Africa, Pacific Area, and Antarctica",
    "KS": "Law of Asia and Eurasia, Africa, Pacific Area, and Antarctica",
    "KT": "Law of Asia and Eurasia, Africa, Pacific Area, and Antarctica",
    "KU": "Law of Asia and Eurasia, Africa, Pacific Area, and Antarctica",
    "KV": "Law of Asia and Eurasia, Africa, Pacific Area, and Antarctica",
    "KW": "Law of Asia and Eurasia, Africa, Pacific Area, and Antarctica",
    "KWX": "Law of Asia and Eurasia, Africa, Pacific Area, and Antarctica",
    "KZ": "Law of nations",
    # Class L — Education
    "L": "Education (General)",
    "LA": "History of education",
    "LB": "Theory and practice of education",
    "LC": "Special aspects of education",
    "LD": "Individual institutions - United States",
    "LE": "Individual institutions - America (except United States)",
    "LF": "Individual institutions - Europe",
    "LG": "Individual institutions - Asia, Africa, Indian Ocean islands, Australia, New Zealand, Pacific islands",
    "LH": "College and school magazines and papers",
    "LJ": "Student fraternities and societies, United States",
    "LT": "Textbooks",
    # Class M — Music
    "M": "Music",
    "ML": "Literature on music",
    "MT": "Musical instruction and study",
    # Class N — Fine Arts
    "N": "Visual arts",
    "NA": "Architecture",
    "NB": "Sculpture",
    "NC": "Drawing. Design. Illustration",
    "ND": "Painting",
    "NE": "Print media",
    "NK": "Decorative arts",
    "NX": "Arts in general",
    # Class P — Language and Literature
    "P": "Philology. Linguistics",
    "PA": "Greek language and literature. Latin language and literature",
    "PB": "Modern languages. Celtic languages",
    "PC": "Romanic languages",
    "PD": "Germanic languages. Scandinavian languages",
    "PE": "English language",
    "PF": "West Germanic languages",
    "PG": "Slavic languages. Baltic languages. Albanian language",
    "PH": "Uralic languages. Basque language",
    "PJ": "Oriental languages and literatures",
    "PK": "Indo-Iranian languages and literatures",
    "PL": "Languages and literatures of Eastern Asia, Africa, Oceania",
    "PM": "Hyperborean, Indian, and artificial languages",
    "PN": "Literature (General)",
    "PQ": "French, Italian, Spanish, and Portuguese literature",
    "PR": "English literature",
    "PS": "American literature",
    "PT": "German, Dutch, Flemish, Afrikaans, Scandinavian, and Icelandic literature",
    "PZ": "Fiction and juvenile belles lettres",
    # Class Q — Science
    "Q": "Science (General)",
    "QA": "Mathematics",
    "QB": "Astronomy",
    "QC": "Physics",
    "QD": "Chemistry",
    "QE": "Geology",
    "QH": "Natural history. Biology",
    "QK": "Botany",
    "QL": "Zoology",
    "QM": "Human anatomy",
    "QP": "Physiology",
    "QR": "Microbiology",
    # Class R — Medicine
    "R": "Medicine (General)",
    "RA": "Public aspects of medicine",
    "RB": "Pathology",
    "RC": "Internal medicine",
    "RD": "Surgery",
    "RE": "Ophthalmology",
    "RF": "Otorhinolaryngology",
    "RG": "Gynecology and obstetrics",
    "RJ": "Pediatrics",
    "RK": "Dentistry",
    "RL": "Dermatology",
    "RM": "Therapeutics. Pharmacology",
    "RS": "Pharmacy and materia medica",
    "RT": "Nursing",
    "RV": "Botanic, Thomsonian, and eclectic medicine",
    "RX": "Homeopathy",
    "RZ": "Other systems of medicine",
    # Class S — Agriculture
    "S": "Agriculture (General)",
    "SB": "Plant culture",
    "SD": "Forestry",
    "SF": "Animal culture",
    "SH": "Aquaculture. Fisheries. Angling",
    "SK": "Hunting sports",
    # Class T — Technology
    "T": "Technology (General)",
    "TA": "Engineering (General). Civil engineering",
    "TC": "Hydraulic engineering. Ocean engineering",
    "TD": "Environmental technology. Sanitary engineering",
    "TE": "Highway engineering. Roads and pavements",
    "TF": "Railroad engineering and operation",
    "TG": "Bridge engineering",
    "TH": "Building construction",
    "TJ": "Mechanical engineering and machinery",
    "TK": "Electrical engineering. Electronics. Nuclear engineering",
    "TL": "Motor vehicles. Aeronautics. Astronautics",
    "TN": "Mining engineering. Metallurgy",
    "TP": "Chemical technology",
    "TR": "Photography",
    "TS": "Manufactures",
    "TT": "Handicrafts. Arts and crafts",
    "TX": "Home economics",
    # Class U — Military Science
    "U": "Military science (General)",
    "UA": "Armies: Organization, distribution, military situation",
    "UB": "Military administration",
    "UC": "Maintenance and transportation",
    "UD": "Infantry",
    "UE": "Cavalry. Armor",
    "UF": "Artillery",
    "UG": "Military engineering. Air forces",
    "UH": "Other services",
    # Class V — Naval Science
    "V": "Naval science (General)",
    "VA": "Navies: Organization, distribution, naval situation",
    "VB": "Naval administration",
    "VC": "Naval maintenance",
    "VD": "Naval seamen",
    "VE": "Marines",
    "VF": "Naval ordnance",
    "VG": "Minor services of navies",
    "VK": "Navigation. Merchant marine",
    "VM": "Naval architecture. Shipbuilding. Marine engineering",
    # Class Z — Bibliography. Library Science
    "Z": "Books (General). Writing. Paleography. Book industries and trade. Libraries. Bibliography",
    "ZA": "Information resources (General)",
}


def subclass_description(code: str) -> str:
    """Best available caption for an LC subclass code.

    Resolution order: the engine's own LC_SUBCLASS_DESC, then the LOC outline
    above, then progressively shorter prefixes (so a three-letter code like
    KFA falls back to KF, then K), then a plain placeholder. The prefix walk
    matters because get_subclass() may hand back three letters for codes like
    DAW, DJK, KBM or the KF state schedules.
    """
    if not isinstance(code, str) or not code:
        return "(no LC subclass)"
    if code in LC_SUBCLASS_DESC:
        return LC_SUBCLASS_DESC[code]
    if code in LCC_SUBCLASS_OUTLINE:
        return LCC_SUBCLASS_OUTLINE[code]
    for cut in range(len(code) - 1, 0, -1):
        stem = code[:cut]
        if stem in LC_SUBCLASS_DESC:
            return f"{LC_SUBCLASS_DESC[stem]} (under {stem})"
        if stem in LCC_SUBCLASS_OUTLINE:
            return f"{LCC_SUBCLASS_OUTLINE[stem]} (under {stem})"
    return f"Subclass {code}"


# ---------------------------------------------------------------------------
# Data loading + prep
# ---------------------------------------------------------------------------

REQUIRED_CIRC_COLS = {
    "Title", "Loan Fiscal Year", "Author", "Call Number",
    "Subjects", "Loans (In House + Not In House)", "Publication Year",
}


@st.cache_data(show_spinner=False)
def load_circulation(file_bytes: bytes, engine_version: int = ENGINE_VERSION) -> pd.DataFrame:
    """Read the circulation CSV and attach LC/discipline metadata.

    Also detects the fiscal-year window and populates the engine's
    FY_COLS / FIRST_FY / LAST_FY / FY_SHORT constants in place, so every
    downstream compute function keys off the actual data.
    """
    df = pd.read_csv(io.BytesIO(file_bytes))
    missing = REQUIRED_CIRC_COLS - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")
    df["LC_Class"] = df["Call Number"].apply(get_class)
    df["LC_Subclass"] = df["Call Number"].apply(get_subclass)
    df["Discipline"] = df["LC_Subclass"].apply(categorize_discipline)
    configure_fy_window(df)
    return df


@st.cache_data(show_spinner=False)
def load_holdings(file_bytes: bytes) -> pd.DataFrame:
    """Read the (optional) holdings CSV and attach LC/discipline metadata."""
    df = pd.read_csv(io.BytesIO(file_bytes))
    title_col = "Title (Normalized)" if "Title (Normalized)" in df.columns else "Title"
    if "Call Number" not in df.columns or title_col not in df.columns:
        raise ValueError("Holdings CSV needs 'Call Number' plus 'Title' or 'Title (Normalized)'")
    df["LC_Subclass"] = df["Call Number"].apply(get_subclass)
    df["Discipline"] = df["LC_Subclass"].apply(categorize_discipline)
    df["title_key"] = df[title_col].apply(normalize_title)
    return df


# ---------------------------------------------------------------------------
# Cached compute — each returns a DataFrame with trend metrics ready to display
# ---------------------------------------------------------------------------

@st.cache_data(show_spinner=False)
def compute_name_index(df: pd.DataFrame):
    """Place pairs and heading spellings learned from the full upload — see learn_name_index()."""
    return learn_name_index(df["Subjects"])


@st.cache_data(show_spinner=False)
def compute_name_variants(df: pd.DataFrame) -> pd.DataFrame:
    """Audit of heading/place forms counted under a canonical form."""
    return name_variant_report(df)


def render_name_variants(df: pd.DataFrame, kind: str, key: str) -> None:
    """Expander listing the merges behind the numbers on this tab."""
    report = compute_name_variants(df)
    report = report[report["Type"] == kind]
    noun = "heading" if kind == "Subject heading" else "place name"
    with st.expander(f"🔗 {len(report):,} {noun} variant(s) counted together"):
        if kind == "Subject heading":
            detail = ("Merges cover place-name forms ('New Orleans--History' / "
                      "'New Orleans (La.)--History'), capitalization, and character "
                      "encoding — two spellings of 'Tremé' can look identical but be "
                      "stored differently. Related or retired headings are never "
                      "merged; see possible variants below.")
        else:
            detail = ("Ambiguous bare names such as 'New York', 'Washington', or "
                      "'Portland' are never merged.")
        st.caption(
            f"Each row is a {noun} form found in the records that was counted "
            f"under another form, so one real trend isn't split into two. {detail} "
            "Titles and loans reflect the selected fiscal years."
        )
        if report.empty:
            st.info("No variants merged for the current selection.")
            return
        st.dataframe(report.drop(columns="Type"), width="stretch", hide_index=True)
        download_button_for_df(
            report, "⬇ Download variant merges CSV",
            "name_variant_merges.csv", key=key,
        )


@st.cache_data(show_spinner=False)
def compute_possible_variants(df: pd.DataFrame) -> pd.DataFrame:
    """Headings that may duplicate another heading — flagged, never merged."""
    return possible_heading_variants(df)


def render_possible_variants(df: pd.DataFrame) -> None:
    """Expander listing retired-LC and hyphen/spacing variants for review."""
    report = compute_possible_variants(df)
    live = int((report["Match in data"] != "\u2014").sum()) if not report.empty else 0
    with st.expander(f"🔎 {len(report):,} possible heading variant(s) to review "
                     f"— not merged ({live:,} with both forms in use)"):
        st.caption(
            "These headings may describe the same topic as another heading, but "
            "they are counted separately because only a person can confirm it. "
            "'Retired LC heading' rows match headings the Library of Congress has "
            "replaced; when 'Match in data' names a heading, use of that topic is "
            "currently split across two rows, so read both trends together. "
            "'(split)' means LC divided the old heading, so records must be "
            "reviewed individually. Every row also points to records whose "
            "headings may need updating."
        )
        if report.empty:
            st.info("No possible variants found for the current selection.")
            return
        st.dataframe(
            report, width="stretch", hide_index=True,
            column_config={"Source": st.column_config.LinkColumn("Source")},
        )
        download_button_for_df(
            report, "⬇ Download possible variants CSV",
            "possible_heading_variants.csv",
            key="dl_possible_variants",
        )


@st.cache_data(show_spinner=False)
def compute_lc_class_shifts(df: pd.DataFrame) -> pd.DataFrame:
    out = add_trend_context(pivot_by_year(df, "LC_Class"), fy_totals(df))
    out["Description"] = out["LC_Class"].map(
        lambda c: LC_CLASS_DESC.get(c, f"{c} - Class {c}")
    )
    out["Discipline"] = out["LC_Class"].apply(categorize_discipline)
    return out[
        ["Discipline", "LC_Class", "Description", *FY_COLS, *trend_cols()]
    ]


@st.cache_data(show_spinner=False)
def compute_lc_subclass_shifts(df: pd.DataFrame) -> pd.DataFrame:
    out = add_trend_context(pivot_by_year(df, "LC_Subclass"), fy_totals(df))
    out["Description"] = out["LC_Subclass"].map(subclass_description)
    out["Discipline"] = out["LC_Subclass"].apply(categorize_discipline)
    return out[
        ["Discipline", "LC_Subclass", "Description", *FY_COLS, *trend_cols()]
    ]


@st.cache_data(show_spinner=False)
def compute_subject_shifts(df: pd.DataFrame) -> pd.DataFrame:
    df2 = df.copy()
    df2["FullHeadings"] = df2["Subjects"].apply(parse_full_headings)
    exploded = df2.explode("FullHeadings").rename(columns={"FullHeadings": "Subject"})
    exploded = exploded[exploded["Subject"].notna() & (exploded["Subject"] != "")]
    subj = add_trend_context(pivot_by_year(exploded, "Subject"), fy_totals(df))

    disc_totals = (
        exploded.groupby(["Subject", "Discipline"])["Loans (In House + Not In House)"]
        .sum().reset_index()
    )
    dominant = (
        disc_totals.sort_values("Loans (In House + Not In House)", ascending=False)
        .drop_duplicates("Subject")[["Subject", "Discipline"]]
    )
    subj = subj.merge(dominant, on="Subject", how="left")
    return subj[
        ["Discipline", "Subject", *FY_COLS, *trend_cols()]
    ]


def split_heading_terms(heading: str) -> list[str]:
    """Split a full LC heading into its component terms.

    'Politics and government--United States--19th century' becomes
    ['Politics and government', 'United States', '19th century'].
    Delegates to heading_terms() so places come back in one
    canonical form: 'Jazz--Louisiana--New Orleans' yields 'New Orleans (La.)',
    the same term a 'New Orleans (La.)--History' heading contributes.
    """
    return heading_terms(heading)


# Level metadata: the two granularities the Subjects × LC tab can work at.
# Keeping the column name, caption resolver and label in one place means the
# compute + render path is identical for both — no parallel code paths.
LC_LEVELS = {
    "LC Class": {
        "col": "LC_Class",
        "describe": lambda c: LC_CLASS_DESC.get(c, f"{c} - Class {c}"),
        "noun": "class",
        "noun_plural": "classes",
    },
    "LC Subclass": {
        "col": "LC_Subclass",
        "describe": subclass_description,
        "noun": "subclass",
        "noun_plural": "subclasses",
    },
}


@st.cache_data(show_spinner=False)
def compute_subject_by_lc(df: pd.DataFrame, granularity: str = "Full headings",
                          level: str = "LC Class") -> pd.DataFrame:
    """Loans per (LC class-or-subclass, subject) pair.

    granularity="Full headings" keeps whole heading strings intact; "Terms"
    splits them on '--' so a term like 'United States' is counted once no
    matter which heading it came from. Either way a term is counted at most
    once per bib row, so a record carrying two headings that both include
    'United States' contributes its loans a single time.

    level picks the LC granularity — class (H) or subclass (HQ). Subclass is
    the sharper cut for collection work but spreads the same loans over ~10x
    the buckets, so cells thin out fast.

    Not mode-specific: this aggregates raw loans across whatever fiscal years
    are selected, so it works the same in snapshot and trend mode.
    """
    spec = LC_LEVELS[level]
    lc_col = spec["col"]

    d = df.copy()
    d["_row_id"] = np.arange(len(d))
    d["_subj"] = d["Subjects"].apply(parse_full_headings)
    exploded = d.explode("_subj")
    exploded = exploded[exploded["_subj"].notna() & (exploded["_subj"] != "")]

    if granularity == "Terms":
        exploded["_subj"] = exploded["_subj"].apply(split_heading_terms)
        exploded = exploded.explode("_subj")
        exploded = exploded[exploded["_subj"].notna() & (exploded["_subj"] != "")]

    # One count per (row, term) — protects against double-counting loans.
    exploded = exploded.drop_duplicates(subset=["_row_id", "_subj"])

    # Records with an unparseable call number have no bucket to sit under.
    exploded = exploded[exploded[lc_col].notna() & (exploded[lc_col] != "")]
    if exploded.empty:
        return pd.DataFrame(
            columns=["Discipline", lc_col, "LC Description",
                     "Subject", "Loans", "Titles"]
        )

    pairs = (
        exploded.groupby([lc_col, "_subj"])
        .agg(Loans=("Loans (In House + Not In House)", "sum"),
             Titles=("Title", "nunique"))
        .reset_index()
        .rename(columns={"_subj": "Subject"})
    )
    pairs["LC Description"] = pairs[lc_col].map(spec["describe"])
    pairs["Discipline"] = pairs[lc_col].apply(categorize_discipline)
    return pairs[
        ["Discipline", lc_col, "LC Description", "Subject", "Loans", "Titles"]
    ].sort_values([lc_col, "Loans"], ascending=[True, False])


@st.cache_data(show_spinner=False)
def compute_subject_breadth(pairs: pd.DataFrame,
                            level: str = "LC Class") -> pd.DataFrame:
    """Collapse the (class-or-subclass, subject) pairs to one row per subject.

    'LC Buckets' is how many distinct classes or subclasses the term shows up
    in — the breadth measure. '% in Top Bucket' says how concentrated it is:
    a term at 98% sits inside one bucket, a term at 30% is genuinely
    cross-cutting.
    """
    spec = LC_LEVELS[level]
    lc_col = spec["col"]
    count_label = f"LC {spec['noun_plural'].capitalize()}"
    top_label = f"Top {spec['noun'].capitalize()}"
    pct_label = f"% in Top {spec['noun'].capitalize()}"
    present_label = f"{spec['noun_plural'].capitalize()} Present"

    if pairs.empty:
        return pd.DataFrame(
            columns=["Subject", count_label, "Loans", "Titles",
                     top_label, f"{top_label} Description", pct_label,
                     present_label]
        )

    totals = (
        pairs.groupby("Subject")
        .agg(**{count_label: (lc_col, "nunique"),
                "Loans": ("Loans", "sum"),
                "Titles": ("Titles", "sum")})
        .reset_index()
    )
    top = (
        pairs.sort_values("Loans", ascending=False)
        .drop_duplicates("Subject")
        [["Subject", lc_col, "LC Description", "Loans"]]
        .rename(columns={lc_col: top_label,
                         "LC Description": f"{top_label} Description",
                         "Loans": "_top_loans"})
    )
    out = totals.merge(top, on="Subject", how="left")
    out[pct_label] = np.where(
        out["Loans"] > 0, out["_top_loans"] / out["Loans"] * 100.0, np.nan
    ).round(1)
    present = (
        pairs.groupby("Subject")[lc_col]
        .apply(lambda s: ", ".join(sorted(set(s))))
        .rename(present_label).reset_index()
    )
    out = out.merge(present, on="Subject", how="left")
    return out[
        ["Subject", count_label, "Loans", "Titles",
         top_label, f"{top_label} Description", pct_label, present_label]
    ].sort_values([count_label, "Loans"], ascending=[False, False])


@st.cache_data(show_spinner=False)
def compute_geographic_shifts(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    df2 = df.copy()
    df2["_row"] = np.arange(len(df2))
    df2["Geographies"] = df2["Subjects"].apply(parse_geographic_terms)
    exploded = df2.explode("Geographies").rename(columns={"Geographies": "Geography"})
    exploded = exploded[exploded["Geography"].notna() & (exploded["Geography"] != "")]
    if exploded.empty:
        return pd.DataFrame(), pd.DataFrame()
    exploded["Region"] = exploded["Geography"].apply(_classify_geography_region)

    totals = fy_totals(df)
    geo = add_trend_context(pivot_by_year(exploded, "Geography"), totals)
    place_regions = (
        exploded[["Geography", "Region"]].drop_duplicates()
        .set_index("Geography")["Region"]
    )
    geo["Region"] = geo["Geography"].map(place_regions)
    geo = geo[
        ["Region", "Geography", *FY_COLS, *trend_cols()]
    ]

    # One count per record per region — a record naming two places in the
    # same region contributes its loans to that region once.
    region = add_trend_context(
        pivot_by_year(exploded.drop_duplicates(["_row", "Region"]), "Region"), totals)
    region = region[
        ["Region", *FY_COLS, *trend_cols()]
    ]
    return geo, region


@st.cache_data(show_spinner=False)
def compute_weeding_candidates(
    df: pd.DataFrame,
    strong: int = 10,
    medium: int = 5,
    weak: int = 3,
    protect_recent_pub_years: int = 5,
) -> pd.DataFrame:
    """Usage-decay weeding, tiered by early demand, with pub-year gate."""
    from datetime import date

    title_yr = (
        df.groupby(["Title", "Author", "Publication Year", "Call Number",
                    "LC_Subclass", "Discipline", "Loan Fiscal Year"])
          ["Loans (In House + Not In House)"].sum().unstack(fill_value=0)
    )
    for fy in FY_COLS:
        if fy not in title_yr.columns:
            title_yr[fy] = 0
    # Auto-split window: first half = early, second half = recent.
    # For a 4-year window this gives [FY0, FY1] / [FY2, FY3]; for an odd-numbered
    # window the later half gets the extra year.
    if len(FY_COLS) < 2:
        raise ValueError("Weeding needs at least 2 fiscal years")
    mid = len(FY_COLS) // 2
    early = list(FY_COLS[:mid])
    recent = list(FY_COLS[mid:])
    title_yr["Early Loans"] = title_yr[early].sum(axis=1)
    title_yr["Recent Loans"] = title_yr[recent].sum(axis=1)
    title_yr["Total Loans"] = title_yr[FY_COLS].sum(axis=1)
    title_yr = title_yr.reset_index()

    pub_num = pd.to_numeric(title_yr["Publication Year"], errors="coerce")
    cutoff = date.today().year - protect_recent_pub_years
    protected = pub_num >= cutoff

    def tier(row):
        if row["Recent Loans"] != 0:
            return None
        if row["Early Loans"] >= strong:
            return "Strong"
        if row["Early Loans"] >= medium:
            return "Medium"
        if row["Early Loans"] >= weak:
            return "Weak"
        return None

    title_yr["Weeding Tier"] = title_yr.apply(tier, axis=1)
    title_yr.loc[protected, "Weeding Tier"] = None

    out = title_yr[title_yr["Weeding Tier"].notna()].copy()
    tier_dtype = pd.CategoricalDtype(["Strong", "Medium", "Weak"], ordered=True)
    out["Weeding Tier"] = out["Weeding Tier"].astype(tier_dtype)
    out = out.sort_values(["Weeding Tier", "Early Loans"],
                          ascending=[True, False])
    return out[
        ["Weeding Tier", "Discipline", "LC_Subclass", "Title", "Author",
         "Publication Year", "Call Number",
         *FY_COLS, "Early Loans", "Recent Loans", "Total Loans"]
    ]


@st.cache_data(show_spinner=False)
def compute_ebook_candidates(df: pd.DataFrame, top_n: int = 25) -> pd.DataFrame:
    title_yr = (
        df.groupby(["Title", "Author", "Call Number", "LC_Subclass",
                    "Discipline", "Loan Fiscal Year"])
          ["Loans (In House + Not In House)"].sum().unstack(fill_value=0)
    )
    for fy in FY_COLS:
        if fy not in title_yr.columns:
            title_yr[fy] = 0
    title_yr["Total Loans"] = title_yr[FY_COLS].sum(axis=1)
    title_yr["Active Years"] = (title_yr[FY_COLS] > 0).sum(axis=1)
    if len(FY_COLS) < 2:
        raise ValueError("E-book analysis needs at least 2 fiscal years")
    mid = len(FY_COLS) // 2
    title_yr["Early Loans"] = title_yr[list(FY_COLS[:mid])].sum(axis=1)
    title_yr["Recent Loans"] = title_yr[list(FY_COLS[mid:])].sum(axis=1)

    def rationale(row):
        rising = row["Recent Loans"] > row["Early Loans"]
        sustained = row["Active Years"] >= 3
        if rising and sustained:
            return "Sustained, rising demand — priority e-book candidate; digital license unlocks multi-user simultaneous access."
        if sustained:
            return "Consistent multi-year demand — strong e-book candidate to reduce shelf wear and support remote access."
        if rising:
            return "Recent demand spike — e-book license would meet current course/research pressure quickly."
        return "High historical volume — evaluate whether digital access would better serve current use."

    ranked = title_yr.sort_values("Total Loans", ascending=False).head(top_n).reset_index()
    ranked["Strategic Case for E-Book Acquisition"] = ranked.apply(rationale, axis=1)
    return ranked[
        ["Title", "Author", "Call Number", "Discipline", *FY_COLS,
         "Early Loans", "Recent Loans", "Active Years", "Total Loans",
         "Strategic Case for E-Book Acquisition"]
    ]


@st.cache_data(show_spinner=False)
def compute_holdings_weeding(circ: pd.DataFrame, holdings: pd.DataFrame) -> pd.DataFrame:
    """Classic weeding: subclasses with the highest % uncirculated holdings."""
    circ_local = circ.copy()
    circ_local["title_key"] = circ_local["Title"].apply(normalize_title)
    per_title = (
        circ_local.groupby("title_key")["Loans (In House + Not In House)"]
        .sum().reset_index()
    )
    merged = holdings.merge(per_title, on="title_key", how="left")
    merged["Loans (In House + Not In House)"] = (
        merged["Loans (In House + Not In House)"].fillna(0)
    )

    stats = merged.groupby(["Discipline", "LC_Subclass"]).agg(
        Total_Holdings=("title_key", "count"),
        Uncirculated_Holdings=(
            "Loans (In House + Not In House)", lambda x: (x == 0).sum()
        ),
    ).reset_index()
    stats["Percent_Uncirculated"] = (
        stats["Uncirculated_Holdings"] / stats["Total_Holdings"] * 100
    ).round(2)
    stats["Description"] = stats["LC_Subclass"].map(subclass_description)
    return stats.sort_values(
        ["Discipline", "Percent_Uncirculated"], ascending=[True, False]
    )


# Snapshot compute functions — used when the user picks a single fiscal year.
# Trend metrics don't apply. Instead every table puts the year in context:
# its share of the year's loans, loans per title, the prior fiscal year, and
# the average of every other year in the upload. They read the FULL upload
# (all years) so that context is there even though only one year is selected.

AGE_BUCKETS = [(0, 5, "0–5 yrs"), (6, 10, "6–10 yrs"), (11, 20, "11–20 yrs"),
               (21, 40, "21–40 yrs"), (41, 10_000, "41+ yrs")]
CIRC_BUCKETS = [(1, 1, "1 loan"), (2, 2, "2 loans"), (3, 5, "3–5"),
                (6, 10, "6–10"), (11, 20, "11–20"), (21, 10**9, "21+")]


def fy_year(fy_label) -> Optional[int]:
    """'FY-2026' -> 2026."""
    import re
    m = re.search(r"(\d{4})", str(fy_label))
    return int(m.group(1)) if m else None


def prior_fy(all_years: list, cur: str) -> Optional[str]:
    """The fiscal year before `cur` in the upload, if there is one."""
    ordered = sorted(all_years, key=lambda f: fy_year(f) or -1)
    i = ordered.index(cur)
    return ordered[i - 1] if i > 0 else None


def year_context(exploded: pd.DataFrame, key: str, cur: str,
                 prior: Optional[str], total_cur: float) -> pd.DataFrame:
    """
    Single-year table for one grouping column, with year-over-year context.

    `exploded` holds every fiscal year (one row per record × key, already
    de-duplicated so a record counts once per key). Returns one row per key
    that had loans in `cur`.
    """
    g = exploded.groupby([key, "Loan Fiscal Year"])[LOANS].sum().unstack(fill_value=0)
    if cur not in g.columns:
        return pd.DataFrame(columns=[key, "Loans"])
    out = pd.DataFrame({"Loans": g[cur]})
    titles = (exploded[exploded["Loan Fiscal Year"] == cur]
              .groupby(key)["Title"].nunique())
    out["Titles"] = titles.reindex(out.index).fillna(0).astype(int)
    out["Loans per Title"] = (out["Loans"] / out["Titles"].replace(0, np.nan)).round(2)
    out["% of FY Loans"] = (out["Loans"] / total_cur * 100).round(2) if total_cur else np.nan
    if prior and prior in g.columns:
        out[f"{prior} Loans"] = g[prior]
        out["Change vs. Prior FY (%)"] = (
            (g[cur] - g[prior]) / g[prior].replace(0, np.nan) * 100).round(1)
        out["Change vs. Prior FY (loans)"] = g[cur] - g[prior]
    others = [c for c in g.columns if c != cur]
    if others:
        avg = g[others].mean(axis=1)
        out["Avg Loans, Other FYs"] = avg.round(1)
        out["vs. Other-FY Avg (%)"] = ((g[cur] - avg) / avg.replace(0, np.nan) * 100).round(1)
    out = out[out["Loans"] > 0].reset_index().rename(columns={"index": key})
    return out.sort_values("Loans", ascending=False)


def _dominant_discipline(exploded: pd.DataFrame, key: str) -> pd.Series:
    """Discipline carrying the most loans for each key (same rule as trend mode)."""
    t = exploded.groupby([key, "Discipline"])[LOANS].sum().reset_index()
    return (t.sort_values(LOANS, ascending=False)
            .drop_duplicates(key).set_index(key)["Discipline"])


@st.cache_data(show_spinner=False)
def compute_lc_snapshot(full: pd.DataFrame, cur: str, prior: Optional[str],
                        level: str = "LC Class") -> pd.DataFrame:
    col = LC_LEVELS[level]["col"]
    total = float(full.loc[full["Loan Fiscal Year"] == cur, LOANS].sum())
    out = year_context(full[full[col].notna()], col, cur, prior, total)
    out.insert(1, "Description", out[col].map(LC_LEVELS[level]["describe"]))
    out.insert(0, "Discipline", out[col].apply(categorize_discipline))
    return out


@st.cache_data(show_spinner=False)
def compute_subject_snapshot(full: pd.DataFrame, cur: str,
                             prior: Optional[str]) -> pd.DataFrame:
    d = full.copy()
    d["Subject"] = d["Subjects"].apply(parse_full_headings)
    exploded = d.explode("Subject")
    exploded = exploded[exploded["Subject"].notna() & (exploded["Subject"] != "")]
    total = float(full.loc[full["Loan Fiscal Year"] == cur, LOANS].sum())
    out = year_context(exploded, "Subject", cur, prior, total)
    out.insert(0, "Discipline", out["Subject"].map(_dominant_discipline(exploded, "Subject")))
    return out


@st.cache_data(show_spinner=False)
def compute_geo_snapshot(full: pd.DataFrame, cur: str,
                         prior: Optional[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    d = full.copy()
    d["_row"] = np.arange(len(d))
    d["Geography"] = d["Subjects"].apply(parse_geographic_terms)
    exploded = d.explode("Geography")
    exploded = exploded[exploded["Geography"].notna() & (exploded["Geography"] != "")]
    if exploded.empty:
        return pd.DataFrame(), pd.DataFrame()
    exploded["Region"] = exploded["Geography"].apply(_classify_geography_region)
    total = float(full.loc[full["Loan Fiscal Year"] == cur, LOANS].sum())
    places = year_context(exploded, "Geography", cur, prior, total)
    regions_of = exploded.drop_duplicates("Geography").set_index("Geography")["Region"]
    places.insert(0, "Region", places["Geography"].map(regions_of))
    regions = year_context(exploded.drop_duplicates(["_row", "Region"]),
                           "Region", cur, prior, total)
    return places, regions


@st.cache_data(show_spinner=False)
def compute_title_distribution(full: pd.DataFrame, cur: str) -> tuple[pd.DataFrame, dict]:
    """
    How the year's loans spread across titles: titles and loans per
    loans-per-title bucket, plus headline concentration figures.
    """
    yr = full[full["Loan Fiscal Year"] == cur]
    per_title = yr.groupby("Title")[LOANS].sum()
    per_title = per_title[per_title > 0].sort_values(ascending=False)
    total = float(per_title.sum())
    rows = []
    for lo, hi, label in CIRC_BUCKETS:
        sel = per_title[(per_title >= lo) & (per_title <= hi)]
        rows.append({"Loans per Title": label, "Titles": len(sel),
                     "% of Titles": round(len(sel) / len(per_title) * 100, 1) if len(per_title) else 0,
                     "Loans": int(sel.sum()),
                     "% of Loans": round(sel.sum() / total * 100, 1) if total else 0})
    n = len(per_title)
    top_n = max(1, int(np.ceil(n * 0.10))) if n else 0
    stats = {
        "titles": n,
        "loans": total,
        "loans_per_title": total / n if n else 0.0,
        "median_loans": float(per_title.median()) if n else 0.0,
        "top10_share": float(per_title.head(top_n).sum() / total * 100) if total else 0.0,
        "single_share": float((per_title == 1).sum() / n * 100) if n else 0.0,
    }
    return pd.DataFrame(rows), stats


@st.cache_data(show_spinner=False)
def compute_pub_age(df: pd.DataFrame) -> pd.DataFrame:
    """
    Loans by the item's age when it was borrowed (fiscal year minus
    publication year), one column per fiscal year in `df`, as % of that
    year's loans. Publication years like 'c2015' or '2015.' are read; rows
    without a usable year land in 'Unknown'.
    """
    d = df[["Loan Fiscal Year", "Publication Year", LOANS]].copy()
    pub = pd.to_numeric(
        d["Publication Year"].astype(str).str.extract(r"(1[4-9]\d\d|20\d\d)")[0],
        errors="coerce")
    fy = d["Loan Fiscal Year"].map(fy_year)
    age = fy - pub
    labels = pd.Series("Unknown", index=d.index)
    for lo, hi, label in AGE_BUCKETS:
        labels[(age >= lo) & (age <= hi)] = label
    labels[age < 0] = "0–5 yrs"   # pre-publication loans of forthcoming items
    d["Age at Loan"] = labels
    tab = d.pivot_table(index="Age at Loan", columns="Loan Fiscal Year",
                        values=LOANS, aggfunc="sum", fill_value=0)
    order = [b[2] for b in AGE_BUCKETS] + ["Unknown"]
    tab = tab.reindex([o for o in order if o in tab.index])
    pct = (tab / tab.sum(axis=0) * 100).round(1)
    pct = pct[sorted(pct.columns, key=lambda f: fy_year(f) or -1)]
    return pct.reset_index()


@st.cache_data(show_spinner=False)
def compute_ebook_snapshot(full: pd.DataFrame, cur: str, prior: Optional[str],
                           top_n: int = 25) -> pd.DataFrame:
    """Top titles in one year, with the rest of the upload as context."""
    t = (full.groupby(["Title", "Author", "Call Number", "Discipline",
                       "Loan Fiscal Year"])[LOANS].sum().unstack(fill_value=0))
    if cur not in t.columns:
        return pd.DataFrame()
    t["Active FYs (all data)"] = (t > 0).sum(axis=1)
    t["Total Loans (all data)"] = t.drop(columns="Active FYs (all data)").sum(axis=1)
    p = t[prior] if prior and prior in t.columns else None

    def why(row):
        prev = row[prior] if p is not None else None
        if row["Active FYs (all data)"] >= 3:
            return "Sustained multi-year demand and top use this year — strong e-book candidate."
        if prev is not None and prev == 0:
            return "New demand this year — check whether it's course-driven before licensing."
        if prev is not None and row[cur] > prev:
            return "Rising from the prior year — e-book would meet current pressure quickly."
        return "High use this year — evaluate whether digital access would serve it better."

    ranked = t.sort_values(cur, ascending=False).head(top_n).reset_index()
    ranked["Strategic Case for E-Book Acquisition"] = ranked.apply(why, axis=1)
    cols = ["Title", "Author", "Call Number", "Discipline", cur]
    if p is not None:
        cols.append(prior)
    cols += ["Active FYs (all data)", "Total Loans (all data)",
             "Strategic Case for E-Book Acquisition"]
    return ranked[cols]


# Subject components — computed once from the whole upload, then filtered to
# the selected fiscal years, so changing the year selection doesn't re-parse.

@st.cache_data(show_spinner=False)
def compute_component_long(full: pd.DataFrame) -> pd.DataFrame:
    return explode_components(full)


@st.cache_data(show_spinner=False)
def compute_component_trends(long: pd.DataFrame, totals: pd.Series,
                             ctype: str) -> pd.DataFrame:
    out = component_shifts(long, totals, ctype)
    if out.empty:
        return out
    lead = ["Discipline", "Term", "Titles"] + (
        ["Period"] if "Period" in out.columns else [])
    return out[lead + [*FY_COLS, *trend_cols()]]


@st.cache_data(show_spinner=False)
def compute_component_snapshot(long: pd.DataFrame, ctype: str, cur: str,
                               prior: Optional[str], total: float) -> pd.DataFrame:
    sub = long[long["Component Type"] == ctype].drop_duplicates(
        ["_row_id", "Term"])
    out = year_context(sub, "Term", cur, prior, total)
    out.insert(0, "Discipline", out["Term"].map(_dominant_discipline(sub, "Term")))
    if ctype == "Chronological subdivision":
        out.insert(2, "Period", out["Term"].map(chronological_period))
    return out


@st.cache_data(show_spinner=False)
def compute_period_rollup(long: pd.DataFrame) -> pd.DataFrame:
    """Chronological subdivisions rolled up to century (one count per record per period)."""
    sub = long[long["Component Type"] == "Chronological subdivision"].copy()
    sub["Period"] = sub["Term"].map(chronological_period)
    return sub.drop_duplicates(["_row_id", "Period"])


# Retention criteria — parsed once from the whole upload; tiers are cheap and
# recomputed on every threshold change.

@st.cache_data(show_spinner=False)
def compute_retention_long(full: pd.DataFrame,
                           engine_version: int = ENGINE_VERSION) -> pd.DataFrame:
    return retention_long(full)


@st.cache_data(show_spinner=False)
def compute_retention_base(long: pd.DataFrame, full: pd.DataFrame, years: tuple,
                           engine_version: int = ENGINE_VERSION) -> dict:
    return retention_base(long, full, list(years))


@st.cache_data(show_spinner=False)
def compute_retention_workbook(ht: pd.DataFrame, sub: pd.DataFrame,
                               gt: pd.DataFrame, years: tuple, settings: tuple,
                               engine_version: int = ENGINE_VERSION) -> bytes:
    return retention_workbook(ht, sub, gt, list(years), dict(settings))


TIER_COLORS = {"Core": "#0B7A55", "Supporting": "#2F6FB3",
               "Review": "#A8571A", "Not a criterion": "#8A8A8A"}


# ---------------------------------------------------------------------------
# Plotly rendering
# ---------------------------------------------------------------------------

def _bar_colors(values):
    return [POS_COLOR if v > 0 else (NEG_COLOR if v < 0 else NEUTRAL_COLOR)
            for v in values]


def make_shift_chart(df: pd.DataFrame, label_col: str, pct_col: str,
                     title: str, r2_col: Optional[str] = "Trend R^2",
                     x_title: Optional[str] = None) -> go.Figure:
    plot_df = df.copy()
    plot_df[pct_col] = pd.to_numeric(plot_df[pct_col], errors="coerce")
    plot_df = plot_df.dropna(subset=[pct_col])
    if plot_df.empty:
        fig = go.Figure()
        fig.add_annotation(text="No data to display for these filters.",
                           x=0.5, y=0.5, showarrow=False)
        return fig
    plot_df = plot_df.sort_values(pct_col, ascending=True)

    colors = _bar_colors(plot_df[pct_col])
    text_labels = [f"{v:+.1f}%" for v in plot_df[pct_col]]

    hover_lines = [f"<b>{lbl}</b><br>Trend %: {v:+.1f}%"
                   for lbl, v in zip(plot_df[label_col], plot_df[pct_col])]
    if r2_col and r2_col in plot_df.columns:
        hover_lines = [
            f"{h}<br>R²: {r:.3f}" if pd.notna(r) else h
            for h, r in zip(hover_lines, plot_df[r2_col])
        ]
    if CONFIDENCE_COL in plot_df.columns:
        hover_lines = [f"{h}<br>Confidence: {c}"
                       for h, c in zip(hover_lines, plot_df[CONFIDENCE_COL])]
    # Add raw FY loans to hover
    fy_lines = []
    for _, row in plot_df.iterrows():
        parts = " · ".join(f"{fy}: {int(row[fy])}" for fy in FY_COLS if fy in row)
        fy_lines.append(parts)
    hover_lines = [f"{h}<br>{fy}" for h, fy in zip(hover_lines, fy_lines)]

    fig = go.Figure(go.Bar(
        y=plot_df[label_col],
        x=plot_df[pct_col],
        orientation="h",
        marker=dict(color=colors, line=dict(width=0)),
        text=text_labels,
        textposition="outside",
        textfont=dict(size=11),
        hovertext=hover_lines,
        hoverinfo="text",
    ))
    max_abs = float(plot_df[pct_col].abs().max())
    limit = max_abs * 1.25 if max_abs > 0 else 10
    fig.add_vline(x=0, line_dash="dash", line_color="#444", line_width=1)
    fig.update_layout(
        title=dict(text=title, x=0.02, xanchor="left",
                   font=dict(size=15, family="system-ui")),
        xaxis=dict(
            title=x_title or (
                f"% change vs. overall circulation (trend fit, {_first_fy()}–{_last_fy()})"
                if pct_col == REL_TREND_COL else
                f"Cumulative % change (trend fit, {_first_fy()}–{_last_fy()})"
            ),
            range=[-limit, limit],
            gridcolor="#eee",
        ),
        yaxis=dict(title="", automargin=True),
        height=max(360, 30 * len(plot_df) + 120),
        plot_bgcolor="white",
        margin=dict(l=0, r=80, t=60, b=50),
        showlegend=False,
    )
    return fig


def top_risers_and_decliners(df: pd.DataFrame, pct_col: str,
                             top_up: int, top_down: int,
                             baseline_col: Optional[str] = None,
                             baseline_min: int = 0) -> pd.DataFrame:
    d = df.copy()
    if baseline_col is not None:
        d = d[d[baseline_col] >= baseline_min]
    d[pct_col] = pd.to_numeric(d[pct_col], errors="coerce")
    d = d.dropna(subset=[pct_col])
    # Sidebar toggle: keep low-R² trends out of the ranked charts. Tables
    # still show every row, with the Trend Confidence column to read by.
    if st.session_state.get("hide_noisy") and CONFIDENCE_COL in d.columns:
        d = d[d[CONFIDENCE_COL] != "Noisy"]
    risers = d[d[pct_col] > 0].nlargest(top_up, pct_col)
    decliners = d[d[pct_col] < 0].nsmallest(top_down, pct_col)
    return pd.concat([risers, decliners])


def make_snapshot_chart(df: pd.DataFrame, label_col: str, value_col: str,
                        title: str, top_n: int = 20) -> go.Figure:
    """Horizontal bar chart of raw loan counts — used in single-year snapshot mode."""
    plot_df = df.head(top_n).sort_values(value_col, ascending=True)
    fig = go.Figure(go.Bar(
        y=plot_df[label_col],
        x=plot_df[value_col],
        orientation="h",
        marker=dict(color=POS_COLOR, line=dict(width=0)),
        text=[f"{int(v):,}" for v in plot_df[value_col]],
        textposition="outside",
        textfont=dict(size=11),
    ))
    fig.update_layout(
        title=dict(text=title, x=0.02, xanchor="left",
                   font=dict(size=15, family="system-ui")),
        xaxis=dict(title="Loans", gridcolor="#eee"),
        yaxis=dict(title="", automargin=True),
        height=max(360, 30 * len(plot_df) + 120),
        plot_bgcolor="white",
        margin=dict(l=0, r=80, t=60, b=50),
        showlegend=False,
    )
    return fig


def make_subject_lc_heatmap(pairs: pd.DataFrame, subjects: list[str],
                            title: str, level: str = "LC Class") -> go.Figure:
    """Subjects (rows) × LC classes or subclasses (columns), shaded by loans.

    Shows where a term's use actually sits: a row lit up in one column is a
    term owned by one bucket, a row with several lit columns is cross-cutting.
    """
    spec = LC_LEVELS[level]
    lc_col = spec["col"]

    def _empty(msg="No data to display for these filters."):
        fig = go.Figure()
        fig.add_annotation(text=msg, x=0.5, y=0.5, showarrow=False)
        fig.update_layout(height=360, plot_bgcolor="white")
        return fig

    if pairs.empty or not subjects:
        return _empty()

    sub = pairs[pairs["Subject"].isin(subjects)]
    mat = sub.pivot_table(index="Subject", columns=lc_col, values="Loans",
                          aggfunc="sum", fill_value=0)
    # Plot in the order handed in, reversed so the strongest lands at the top.
    mat = mat.reindex(index=[s for s in subjects if s in mat.index]).iloc[::-1]
    mat = mat.loc[:, mat.sum(axis=0) > 0]
    if mat.empty:
        return _empty()

    describe = spec["describe"]
    hover = [
        [f"<b>{subj}</b><br>{spec['noun'].capitalize()} {code} — "
         f"{describe(code)}<br>Loans: {int(val):,}"
         for code, val in zip(mat.columns, row)]
        for subj, row in zip(mat.index, mat.values)
    ]
    fig = go.Figure(go.Heatmap(
        z=mat.values,
        x=list(mat.columns),
        y=list(mat.index),
        colorscale=[[0, "#F5F5F5"], [1, POS_COLOR]],
        hovertext=hover,
        hoverinfo="text",
        colorbar=dict(title="Loans"),
    ))
    fig.update_layout(
        title=dict(text=title, x=0.02, xanchor="left",
                   font=dict(size=15, family="system-ui")),
        xaxis=dict(title=level, side="top", type="category",
                   tickangle=-45 if len(mat.columns) > 12 else 0),
        yaxis=dict(title="", automargin=True, type="category"),
        height=max(400, 24 * len(mat) + 160),
        # Wide subclass matrices need room for the rotated tick labels.
        width=None,
        plot_bgcolor="white",
        margin=dict(l=0, r=40, t=110 if len(mat.columns) > 12 else 90, b=40),
    )
    return fig


def download_button_for_df(df: pd.DataFrame, label: str, filename: str,
                            key: Optional[str] = None):
    csv = df.to_csv(index=False).encode("utf-8")
    st.download_button(label=label, data=csv, file_name=filename,
                       mime="text/csv", key=key)



# ===========================================================================
# 3. DASHBOARD UI
# ===========================================================================

def run_dashboard() -> None:
    """The Streamlit app (`streamlit run analysis_dashboard.py`)."""
    st.set_page_config(
        page_title="Collection Trend Analysis",
        page_icon="📚",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    # ---------------------------------------------------------------------------

    st.title("📚 Collection Trend Analysis")
    if FY_COLS:
        st.caption(f"Fiscal-year window: {_first_fy()} → {_last_fy()}  ·  "
                   f"trend metrics fit a line through all {len(FY_COLS)} years, "
                   "so interior spikes and dips register in the shift number.")
    else:
        st.caption("Upload a physical-usage CSV to begin. Trend metrics fit a "
                   "line through every fiscal year in the file, so interior "
                   "spikes and dips register in the shift number.")

    # ----- Sidebar --------------------------------------------------------------
    with st.sidebar:
        st.header("Data Input")
        circ_file = st.file_uploader(
            "Physical usage CSV (required)",
            type=["csv"],
            help="One row per Title × Fiscal Year with a 'Loans (In House + Not In House)' column.",
        )
        holdings_file = st.file_uploader(
            "Holdings CSV (optional)",
            type=["csv"],
            help="Enables the classic uncirculated-holdings weeding analysis. "
                 "Needs 'Call Number' plus 'Title' or 'Title (Normalized)'.",
        )
        st.markdown("---")

        with st.expander("Analysis parameters", expanded=False):
            top_up = st.slider("Risers to show", 5, 25, 12, key="top_up")
            top_down = st.slider("Decliners to show", 5, 25, 12, key="top_down")
            _baseline_fy = _first_fy() or "first FY"
            min_baseline_subj = st.number_input(
                f"Subject baseline: min {_baseline_fy} loans",
                min_value=1, max_value=200, value=25,
                help="Filters out noise from headings with tiny baselines.",
            )
            min_baseline_geo = st.number_input(
                f"Geography baseline: min {_baseline_fy} loans",
                min_value=1, max_value=200, value=20,
            )
            min_baseline_sub = st.number_input(
                f"LC subclass baseline: min {_baseline_fy} loans",
                min_value=1, max_value=500, value=50,
            )
            st.markdown("**Weeding tier thresholds** (early-window loans):")
            weed_strong = st.number_input("Strong ≥", 1, 100, 10)
            weed_medium = st.number_input("Medium ≥", 1, 100, 5)
            weed_weak = st.number_input("Weak ≥", 1, 100, 3)
            weed_pub_grace = st.number_input(
                "Protect items published within last N years", 0, 20, 5,
            )

        with st.expander("Trend options", expanded=False):
            mover_choice = st.radio(
                "Rank risers & decliners by",
                ["Raw loans", "Share of overall circulation"],
                key="mover_metric",
                help="Raw loans: the cumulative trend in loan counts. Share of "
                     "overall circulation: the same trend after removing the "
                     "collection-wide rise or fall, so a subject that dropped 20% "
                     "while all print use dropped 20% reads as flat.",
            )
            st.checkbox(
                f"Hide noisy trends (R² < {R2_CONFIDENT}) from charts",
                key="hide_noisy",
                help="Charts rank only trends whose yearly values follow a "
                     "consistent line. Tables still list every row.",
            )
        MOVER_COL = REL_TREND_COL if mover_choice.startswith("Share") else RAW_TREND_COL

        with st.expander("About this tool", expanded=False):
            first_fy = _first_fy() or "the first fiscal year"
            n_fys = len(FY_COLS) if FY_COLS else "all"
            st.markdown(
                f"""
                **What it does.** Reads a physical-circulation CSV and produces
                trend analyses for LC classifications, subject headings (full LC
                headings), and geographic mentions across the fiscal-year window,
                plus tiered weeding and e-book candidate lists.

                **Metric.** Every "% change" is a cumulative trend fit — a linear
                regression through all {n_fys} fiscal-year totals, expressed as a
                percentage of the {first_fy} baseline. This means a subject that
                went 100 → 200 → 200 → 100 shows near-zero movement (returned to
                baseline) rather than the "0% change" you'd get from an endpoint
                comparison. R² tells you how well the straight line actually fits
                the yearly points — trust the direction when R² is high, treat noisy
                trends as directional guidance rather than gospel.

                **Name variants.** Place names written different ways — "New
                Orleans", "New Orleans (La.)", "Louisiana--New Orleans" — are
                counted as one place and one heading, so recataloging doesn't show
                up as a fake decline in one form and a fake rise in the other.
                Headings that differ only in capitalization or character encoding
                are merged too. The 🔗 expanders list every merge. Headings LC has
                retired, and near-duplicates, are only flagged (🔎 on the Subject
                Headings tab), never merged.
                """
            )

    if circ_file is None:
        st.info("👈 Upload a physical-usage CSV in the sidebar to begin.")
        st.markdown("### Expected columns")
        st.code(", ".join(sorted(REQUIRED_CIRC_COLS)), language="text")
        st.stop()

    # ----- Load data ------------------------------------------------------------
    try:
        circ_full = load_circulation(circ_file.getvalue(), ENGINE_VERSION)
    except Exception as exc:
        st.error(f"Could not read circulation CSV: {exc}")
        st.stop()

    # Learn place pairs and heading spellings from the whole upload (not just the
    # selected years) so variant merging doesn't change with the FY selection.
    configure_name_index(compute_name_index(circ_full))

    holdings_df = None
    if holdings_file is not None:
        try:
            holdings_df = load_holdings(holdings_file.getvalue())
        except Exception as exc:
            st.warning(f"Holdings CSV skipped: {exc}")

    # ----- Fiscal-year selection ------------------------------------------------
    # Which years to include in the analysis. Defaults to the whole detected window
    # so nothing changes for users who just want to look at everything at once.
    all_years = sorted(circ_full["Loan Fiscal Year"].dropna().unique().tolist())

    st.markdown("### Fiscal years to analyze")
    c_years, c_mode = st.columns([3, 1])
    with c_years:
        selected_years = st.multiselect(
            "Include these fiscal years",
            options=all_years,
            default=all_years,
            help="Pick any subset. Choose 2+ for trend analysis; choose 1 to see "
                 "that year on its own as a snapshot.",
        )
    with c_mode:
        if len(selected_years) >= 2:
            st.success(f"**Trend mode** · {len(selected_years)} years")
        elif len(selected_years) == 1:
            st.info(f"**Snapshot mode** · {selected_years[0]}")
        else:
            st.error("Pick at least one FY")

    if not selected_years:
        st.stop()

    # Filter to just the selected FYs and re-run window detection so every
    # downstream compute uses the picked window (not the full uploaded window)
    circ_df = circ_full[circ_full["Loan Fiscal Year"].isin(selected_years)].copy()
    configure_fy_window(circ_df)
    is_snapshot = len(selected_years) == 1
    # In snapshot mode, the year before the selected one (from the whole upload)
    # is the comparison point for every "vs. prior FY" column.
    cur_fy = selected_years[0] if is_snapshot else None
    prev_fy = prior_fy(all_years, cur_fy) if is_snapshot else None

    # ----- Header stats ---------------------------------------------------------
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Rows (selected FYs)", f"{len(circ_df):,}")
    c2.metric("Unique titles", f"{circ_df['Title'].nunique():,}")
    c3.metric(
        f"Total loans ({_fy_label() or 'selected FYs'})",
        f"{int(circ_df['Loans (In House + Not In House)'].sum()):,}",
    )
    c4.metric(
        "Holdings loaded",
        f"{len(holdings_df):,}" if holdings_df is not None else "—",
    )

    # ----- Compute --------------------------------------------------------------
    if is_snapshot:
        with st.spinner("Building single-year snapshot…"):
            snap_lc_class = compute_lc_snapshot(circ_full, cur_fy, prev_fy, "LC Class")
            snap_lc_sub = compute_lc_snapshot(circ_full, cur_fy, prev_fy, "LC Subclass")
            snap_subj = compute_subject_snapshot(circ_full, cur_fy, prev_fy)
            snap_geo, snap_region = compute_geo_snapshot(circ_full, cur_fy, prev_fy)
            title_dist, title_stats = compute_title_distribution(circ_full, cur_fy)
            ebook_df = compute_ebook_snapshot(circ_full, cur_fy, prev_fy)
            holdings_weed_df = (
                compute_holdings_weeding(circ_df, holdings_df)
                if holdings_df is not None else None
            )
        # Placeholders — the trend tables aren't used in snapshot mode
        lc_class_df = lc_sub_df = subj_df = None
        geo_df = region_df = None
        weeding_df = None
    else:
        with st.spinner("Running trend analysis…"):
            lc_class_df = compute_lc_class_shifts(circ_df)
            lc_sub_df = compute_lc_subclass_shifts(circ_df)
            subj_df = compute_subject_shifts(circ_df)
            geo_df, region_df = compute_geographic_shifts(circ_df)
            weeding_df = compute_weeding_candidates(
                circ_df,
                strong=weed_strong, medium=weed_medium, weak=weed_weak,
                protect_recent_pub_years=weed_pub_grace,
            )
            ebook_df = compute_ebook_candidates(circ_df)
            holdings_weed_df = (
                compute_holdings_weeding(circ_df, holdings_df)
                if holdings_df is not None else None
            )
        snap_lc_class = snap_lc_sub = snap_subj = None
        snap_geo = snap_region = None

    # ----- Tabs -----------------------------------------------------------------
    tab_labels = [
        "🏠 Overview",
        "LC Class",
        "LC Subclass",
        "Subject Headings",
        "Subject Components",
        "Subjects × LC",
        "Geographic",
        "Weeding",
        "Retention Criteria",
        "E-Book Candidates",
    ]
    if holdings_weed_df is not None:
        tab_labels.append("Holdings Weeding")
    tab_labels.append("📘 Guide")

    # Keyed by label rather than position — the Holdings tab is conditional and
    # positional indices break every time a tab is inserted.
    tabs = dict(zip(tab_labels, st.tabs(tab_labels)))

    # --- Overview ---------------------------------------------------------------
    def render_pub_age(df: pd.DataFrame, key: str) -> None:
        """Share of loans by the item's age when borrowed, one bar group per FY."""
        age = compute_pub_age(df)
        if age.empty:
            return
        st.markdown("**How old is what gets borrowed?** Share of each year's loans "
                    "by the item's age at the time of loan (fiscal year − "
                    "publication year).")
        fy_cols = [c for c in age.columns if c != "Age at Loan"]
        fig = go.Figure()
        shades = ["#C9DDCD", "#9CC3A5", "#6FA97C", "#3E8E4F", "#2A6436", "#183B20"]
        for i, fy in enumerate(fy_cols):
            fig.add_trace(go.Bar(
                x=age["Age at Loan"], y=age[fy], name=fy,
                marker_color=shades[min(i + max(0, 6 - len(fy_cols)), 5)],
                text=[f"{v:.0f}%" for v in age[fy]], textposition="outside",
            ))
        fig.update_layout(
            barmode="group", plot_bgcolor="white", height=380,
            yaxis=dict(title="% of the year's loans", gridcolor="#eee"),
            xaxis=dict(title="Age of item at loan"),
            margin=dict(l=0, r=20, t=30, b=40),
            legend=dict(orientation="h", y=1.08),
        )
        st.plotly_chart(fig, width="stretch", key=f"chart_pub_age_{key}")
        st.caption("A rising share in the older buckets means the collection's "
                   "backfile is doing more of the work; a rising share in 0–5 "
                   "years means use is concentrating in new purchases.")
        download_button_for_df(age, "⬇ Download age-at-loan CSV",
                               "loans_by_publication_age.csv", key=f"dl_pub_age_{key}")


    with tabs["🏠 Overview"]:
        if is_snapshot:
            st.subheader(f"Snapshot — {cur_fy}")
            context = (f"Compared with {prev_fy} (the prior year in your file) and "
                       "with the average of every other year uploaded."
                       if prev_fy else
                       "No earlier fiscal year in the file, so year-over-year "
                       "columns are omitted; other-year averages appear when "
                       "later years are uploaded.")
            st.caption(f"Single fiscal year selected. {context} Trend fitting is "
                       "off — there's nothing to fit a line through.")

            prev_total = (float(circ_full.loc[circ_full["Loan Fiscal Year"] == prev_fy,
                                              LOANS].sum()) if prev_fy else None)
            m1, m2, m3, m4 = st.columns(4)
            m1.metric(
                f"Loans in {cur_fy}", f"{int(title_stats['loans']):,}",
                (f"{(title_stats['loans'] - prev_total) / prev_total * 100:+.1f}% vs. {prev_fy}"
                 if prev_total else None),
            )
            m2.metric("Titles that circulated", f"{title_stats['titles']:,}")
            m3.metric("Loans per circulating title",
                      f"{title_stats['loans_per_title']:.2f}",
                      help=f"Median: {title_stats['median_loans']:.0f}")
            m4.metric("Loans from the top 10% of titles",
                      f"{title_stats['top10_share']:.0f}%",
                      help="How concentrated use is. High values mean a small set "
                           "of titles (often course texts) carries the year.")

            cA, cB = st.columns(2)
            with cA:
                st.metric(
                    "Top LC class",
                    snap_lc_class.iloc[0]["Description"] if not snap_lc_class.empty else "—",
                    f"{int(snap_lc_class.iloc[0]['Loans']):,} loans" if not snap_lc_class.empty else "",
                    delta_color="off",
                )
                if not snap_subj.empty:
                    st.metric("Top subject heading", snap_subj.iloc[0]["Subject"],
                              f"{int(snap_subj.iloc[0]['Loans']):,} loans",
                              delta_color="off")
            with cB:
                if not snap_geo.empty:
                    st.metric("Top geographic mention", snap_geo.iloc[0]["Geography"],
                              f"{int(snap_geo.iloc[0]['Loans']):,} loans",
                              delta_color="off")
                if not snap_region.empty:
                    st.metric("Top region", snap_region.iloc[0]["Region"],
                              f"{int(snap_region.iloc[0]['Loans']):,} loans",
                              delta_color="off")

            st.markdown("---")
            st.markdown(f"**How loans spread across titles — {cur_fy}**")
            st.caption(f"{title_stats['single_share']:.0f}% of circulating titles "
                       "were borrowed exactly once.")
            cD, cE = st.columns([3, 2])
            with cD:
                fig = go.Figure()
                fig.add_trace(go.Bar(x=title_dist["Loans per Title"], y=title_dist["% of Titles"],
                                     name="% of titles", marker_color="#9CC3A5"))
                fig.add_trace(go.Bar(x=title_dist["Loans per Title"], y=title_dist["% of Loans"],
                                     name="% of loans", marker_color=POS_COLOR))
                fig.update_layout(barmode="group", plot_bgcolor="white", height=340,
                                  yaxis=dict(title="%", gridcolor="#eee"),
                                  xaxis=dict(title="Loans per title this year"),
                                  margin=dict(l=0, r=20, t=20, b=40),
                                  legend=dict(orientation="h", y=1.1))
                st.plotly_chart(fig, width="stretch", key="chart_title_dist")
            with cE:
                st.dataframe(title_dist, width="stretch", hide_index=True)

            if prev_fy and "Change vs. Prior FY (%)" in snap_lc_sub.columns:
                st.markdown("---")
                st.markdown(f"**Biggest LC subclass moves, {prev_fy} → {cur_fy}**")
                st.caption(f"Only subclasses with at least {min_baseline_sub} loans in "
                           f"{prev_fy} (sidebar: LC subclass baseline), so small "
                           "subclasses don't dominate on percentages.")
                yoy = snap_lc_sub[snap_lc_sub[f"{prev_fy} Loans"] >= min_baseline_sub]
                yoy = top_risers_and_decliners(yoy, "Change vs. Prior FY (%)", 8, 8)
                st.plotly_chart(
                    make_shift_chart(yoy, "Description", "Change vs. Prior FY (%)",
                                     f"LC Subclasses — {prev_fy} → {cur_fy}", r2_col=None,
                                     x_title=f"% change in loans, {prev_fy} → {cur_fy}"),
                    width="stretch", key="chart_yoy_subclass",
                )

            st.markdown("---")
            render_pub_age(circ_full[circ_full["Loan Fiscal Year"].isin(
                [f for f in (prev_fy, cur_fy) if f])], key="snap")

            if not snap_region.empty:
                st.markdown("---")
                st.plotly_chart(
                    make_snapshot_chart(snap_region, "Region", "Loans",
                                        f"Loans by Region — {cur_fy}"),
                    width="stretch", key="chart_snap_region",
                )
        else:
            st.subheader("Highlights")

            # Collection-wide baseline first: every subject/class trend should be
            # read against what circulation did as a whole.
            totals = fy_totals(circ_df)
            tdf = pd.DataFrame({"FY": totals.index, "Loans": totals.values})
            overall = pivot_by_year(circ_df.assign(_all="All"), "_all").iloc[0]
            o1, o2 = st.columns([1, 2])
            with o1:
                st.metric("Overall circulation trend",
                          f"{float(overall[RAW_TREND_COL]):+.1f}%"
                          if pd.notna(overall[RAW_TREND_COL]) else "—",
                          help="Trend fit through total loans per year, as % of "
                               "the first year. The 'vs. overall circulation' "
                               "columns subtract this out.")
                st.metric("Trend R²", f"{float(overall['Trend R^2']):.2f}"
                          if pd.notna(overall["Trend R^2"]) else "—")
            with o2:
                fig = go.Figure(go.Bar(x=tdf["FY"], y=tdf["Loans"], marker_color=POS_COLOR,
                                       text=[f"{int(v):,}" for v in tdf["Loans"]],
                                       textposition="outside"))
                fig.update_layout(plot_bgcolor="white", height=260,
                                  yaxis=dict(title="Total loans", gridcolor="#eee"),
                                  margin=dict(l=0, r=20, t=20, b=30))
                st.plotly_chart(fig, width="stretch", key="chart_totals")
            st.caption(
                f"Risers and decliners below are ranked by "
                f"**{'share of overall circulation' if MOVER_COL == REL_TREND_COL else 'raw loans'}** "
                "(change this under Trend options in the sidebar)."
            )

            def _top_movers_summary(df, label_col, name):
                d = df.copy()
                d[MOVER_COL] = pd.to_numeric(d[MOVER_COL], errors="coerce")
                d = d.dropna(subset=[MOVER_COL])
                if d.empty:
                    return
                riser = d.nlargest(1, MOVER_COL).iloc[0]
                decliner = d.nsmallest(1, MOVER_COL).iloc[0]
                cA, cB = st.columns(2)
                cA.metric(f"{name} — biggest riser", f"{riser[label_col]}",
                          f"{riser[MOVER_COL]:+.1f}%")
                cB.metric(f"{name} — biggest decliner", f"{decliner[label_col]}",
                          f"{decliner[MOVER_COL]:+.1f}%")

            _top_movers_summary(top_risers_and_decliners(lc_class_df, MOVER_COL, 25, 25),
                                "Description", "LC Class")
            _top_movers_summary(
                top_risers_and_decliners(subj_df, MOVER_COL,
                                         25, 25, _first_fy(), min_baseline_subj),
                "Subject", "Subject Heading",
            )
            if not geo_df.empty:
                _top_movers_summary(
                    top_risers_and_decliners(geo_df, MOVER_COL,
                                             25, 25, _first_fy(), min_baseline_geo),
                    "Geography", "Geography",
                )

            st.markdown("---")
            render_pub_age(circ_df, key="trend")

            st.markdown("---")
            st.markdown("**Region-level roll-up** (continent buckets across the "
                        "selected fiscal years)")
            if not region_df.empty:
                st.plotly_chart(
                    make_shift_chart(
                        region_df, "Region", MOVER_COL,
                        "Geographic Mentions by Region — Cumulative Trend",
                    ),
                    width="stretch",
                )

    # --- LC Class ---------------------------------------------------------------
    with tabs["LC Class"]:
        if is_snapshot:
            st.subheader(f"LC Class — {selected_years[0]} Snapshot")
            disc_choice = st.selectbox(
                "Filter by discipline",
                ["All disciplines"] + list(DISCIPLINE_ORDER),
                key="lc_class_disc_snap",
            )
            d = snap_lc_class if disc_choice == "All disciplines" \
                else snap_lc_class[snap_lc_class["Discipline"] == disc_choice]
            st.plotly_chart(
                make_snapshot_chart(d, "Description", "Loans",
                                    f"LC Classes by Loans — {selected_years[0]}"),
                width="stretch",
            )
            st.dataframe(d, width="stretch", hide_index=True)
            download_button_for_df(
                snap_lc_class, "⬇ Download snapshot CSV",
                "lc_class_snapshot.csv",
                key="dl_lc_class_snap",
            )
        else:
            st.subheader("LC Class Shifts")
            disc_choice = st.selectbox(
                "Filter by discipline",
                ["All disciplines"] + list(DISCIPLINE_ORDER),
                key="lc_class_disc",
            )
            d = lc_class_df if disc_choice == "All disciplines" \
                else lc_class_df[lc_class_df["Discipline"] == disc_choice]
            st.plotly_chart(
                make_shift_chart(d, "Description", MOVER_COL,
                                 f"LC Class Shifts — {disc_choice}"),
                width="stretch",
            )
            st.dataframe(
                d.sort_values(MOVER_COL, ascending=False),
                width="stretch", hide_index=True,
            )
            download_button_for_df(lc_class_df,
                                   "⬇ Download LC Class shifts CSV",
                                   "lc_class_circulation_shifts.csv",
                                   key="dl_lc_class")

    # --- LC Subclass ------------------------------------------------------------
    with tabs["LC Subclass"]:
        if is_snapshot:
            st.subheader(f"LC Subclass — {selected_years[0]} Snapshot")
            disc_choice = st.selectbox(
                "Filter by discipline",
                ["All disciplines"] + list(DISCIPLINE_ORDER),
                key="lc_sub_disc_snap",
            )
            d = snap_lc_sub if disc_choice == "All disciplines" \
                else snap_lc_sub[snap_lc_sub["Discipline"] == disc_choice]
            st.plotly_chart(
                make_snapshot_chart(d, "Description", "Loans",
                                    f"Top LC Subclasses — {selected_years[0]}",
                                    top_n=25),
                width="stretch",
            )
            st.dataframe(d, width="stretch", hide_index=True)
            download_button_for_df(
                snap_lc_sub, "⬇ Download snapshot CSV",
                "lc_subclass_snapshot.csv",
                key="dl_lc_sub_snap",
            )
        else:
            st.subheader("LC Subclass Shifts — Greatest Cumulative Movement")
            disc_choice = st.selectbox(
                "Filter by discipline",
                ["All disciplines"] + list(DISCIPLINE_ORDER),
                key="lc_sub_disc",
            )
            d = lc_sub_df if disc_choice == "All disciplines" \
                else lc_sub_df[lc_sub_df["Discipline"] == disc_choice]

            top_movers = top_risers_and_decliners(
                d, MOVER_COL,
                top_up=8, top_down=8,
                baseline_col=_first_fy(), baseline_min=min_baseline_sub,
            )
            st.plotly_chart(
                make_shift_chart(
                    top_movers, "Description", MOVER_COL,
                    f"LC Subclasses — Top Movers ({disc_choice})",
                ),
                width="stretch",
            )
            st.markdown("**Full subclass detail (all rows for this discipline):**")
            st.dataframe(
                d.sort_values(MOVER_COL, ascending=False),
                width="stretch", hide_index=True,
            )
            download_button_for_df(lc_sub_df,
                                   "⬇ Download LC Subclass shifts CSV",
                                   "lc_subclass_circulation_shifts.csv",
                                   key="dl_lc_sub")

    # --- Subject Headings -------------------------------------------------------
    with tabs["Subject Headings"]:
        if is_snapshot:
            st.subheader(f"Subject Headings — {selected_years[0]} Snapshot")
            st.caption("Full LC heading strings ranked by loans this fiscal year.")
            disc_choice = st.selectbox(
                "Filter by discipline",
                ["All disciplines"] + list(DISCIPLINE_ORDER),
                key="subj_disc_snap",
            )
            d = snap_subj if disc_choice == "All disciplines" \
                else snap_subj[snap_subj["Discipline"] == disc_choice]
            st.plotly_chart(
                make_snapshot_chart(d, "Subject", "Loans",
                                    f"Top Subject Headings — {selected_years[0]}",
                                    top_n=25),
                width="stretch",
            )
            search_term = st.text_input(
                "🔍 Search subject headings",
                placeholder="e.g. 'African American', 'Louisiana', 'artificial'",
                key="subj_search_snap",
            )
            display = d
            if search_term:
                display = display[display["Subject"].str.contains(
                    search_term, case=False, na=False)]
            st.dataframe(display, width="stretch", hide_index=True)
            download_button_for_df(
                snap_subj, "⬇ Download snapshot CSV",
                "subject_snapshot.csv",
                key="dl_subj_snap",
            )
        else:
            st.subheader("Subject Heading Shifts (full LC headings)")
            st.caption("Full heading strings — 'Politics and government--United States' "
                       "stays distinct from 'Politics and government--France', while "
                       "place-name variants of the same heading are counted together.")
            disc_choice = st.selectbox(
                "Filter by discipline",
                ["All disciplines"] + list(DISCIPLINE_ORDER),
                key="subj_disc",
            )
            d = subj_df if disc_choice == "All disciplines" \
                else subj_df[subj_df["Discipline"] == disc_choice]

            top_movers = top_risers_and_decliners(
                d, MOVER_COL,
                top_up=top_up, top_down=top_down,
                baseline_col=_first_fy(), baseline_min=min_baseline_subj,
            )
            st.plotly_chart(
                make_shift_chart(
                    top_movers, "Subject", MOVER_COL,
                    f"Subject Headings — Top Risers & Decliners ({disc_choice})",
                ),
                width="stretch",
            )
            search_term = st.text_input(
                "🔍 Search subject headings",
                placeholder="e.g. 'African American', 'Louisiana', 'artificial'",
                key="subj_search",
            )
            display = d
            if search_term:
                display = display[display["Subject"].str.contains(
                    search_term, case=False, na=False)]
            st.dataframe(
                display.sort_values(MOVER_COL, ascending=False),
                width="stretch", hide_index=True,
            )
            download_button_for_df(subj_df,
                                   "⬇ Download subject-heading shifts CSV",
                                   "subject_term_shifts.csv",
                                   key="dl_subj")
        render_name_variants(circ_df, "Subject heading", key="dl_variants_subj")
        render_possible_variants(circ_df)

    # --- Subject Components -----------------------------------------------------
    # Each heading broken into its parts: head term ($a), topical ($x),
    # geographic ($z), chronological ($y), and form ($v) subdivisions. Answers
    # "what kinds of topics / places / periods / formats are people using?"
    # separately, instead of only as whole heading strings.
    COMPONENT_HELP = {
        "Head term": "The main topic, person, or place the heading starts with "
                     "('African Americans' in 'African Americans--Civil rights--Louisiana').",
        "Topical subdivision": "Aspects of the topic: 'Civil rights', 'History', "
                               "'Social aspects', 'Study and teaching'.",
        "Geographic subdivision": "Places named after the head term, in one "
                                  "canonical form. Places used as head terms are in Head term.",
        "Chronological subdivision": "Dates and periods: '20th century', '1945-1989', "
                                     "'Civil War, 1861-1865'. Also rolled up to centuries below.",
        "Form subdivision": "What the item is rather than what it's about: "
                            "'Biography', 'Juvenile literature', 'Periodicals', 'Fiction'.",
    }

    with tabs["Subject Components"]:
        st.subheader("Subject Heading Components")
        st.caption(
            "Every heading is split into its parts and each part is counted on its "
            "own, once per record. The export doesn't carry MARC subfield codes, so "
            "parts are identified by position and pattern: the first part is the "
            "head term; places, dates, and common LC form subdivisions are "
            "recognized; everything else is a topical subdivision. 'History' is "
            "topical, following LC."
        )
        with st.spinner("Splitting headings into components…"):
            comp_long_all = compute_component_long(circ_full)
        comp_long = comp_long_all[comp_long_all["Loan Fiscal Year"].isin(selected_years)]

        if comp_long.empty:
            st.info("No subject headings found for the current selection.")
        else:
            summary = component_summary(comp_long)
            st.markdown(f"#### What the headings are made of — {_fy_label()}")
            st.dataframe(summary, width="stretch", hide_index=True)
            st.caption("'% of Records with Subjects' is how often each kind of part "
                       "appears. 'Loans on Those Records' counts each record once, "
                       "however many parts of that kind it carries.")

            st.divider()
            c_type, c_disc = st.columns([2, 1])
            with c_type:
                ctype = st.radio("Component", COMPONENT_TYPES, horizontal=True,
                                 key="comp_type")
            with c_disc:
                comp_disc = st.selectbox("Filter by discipline",
                                         ["All disciplines"] + list(DISCIPLINE_ORDER),
                                         key="comp_disc")
            st.caption(COMPONENT_HELP[ctype])

            if is_snapshot:
                total_cur = float(circ_df[LOANS].sum())
                comp_tbl = compute_component_snapshot(comp_long_all, ctype, cur_fy,
                                                      prev_fy, total_cur)
            else:
                comp_tbl = compute_component_trends(comp_long, fy_totals(circ_df), ctype)
            if comp_disc != "All disciplines" and not comp_tbl.empty:
                comp_tbl = comp_tbl[comp_tbl["Discipline"] == comp_disc]

            if comp_tbl.empty:
                st.info("No terms of this kind for the current filters.")
            else:
                if is_snapshot:
                    st.plotly_chart(
                        make_snapshot_chart(comp_tbl, "Term", "Loans",
                                            f"Top {ctype}s — {cur_fy}", top_n=25),
                        width="stretch", key="chart_comp_snap",
                    )
                else:
                    movers = top_risers_and_decliners(
                        comp_tbl, MOVER_COL, top_up=top_up, top_down=top_down,
                        baseline_col=_first_fy(), baseline_min=min_baseline_subj,
                    )
                    st.plotly_chart(
                        make_shift_chart(movers, "Term", MOVER_COL,
                                         f"{ctype}s — Top Risers & Decliners ({comp_disc})"),
                        width="stretch", key="chart_comp_trend",
                    )
                    st.caption(f"Charted terms need at least {min_baseline_subj} loans "
                               f"in {_first_fy()} (sidebar: subject baseline).")

                comp_search = st.text_input("🔍 Search terms",
                                            placeholder="e.g. 'History', 'Louisiana', '20th'",
                                            key="comp_search")
                shown = comp_tbl
                if comp_search:
                    shown = shown[shown["Term"].str.contains(comp_search, case=False, na=False)]
                sort_col = "Loans" if is_snapshot else "Mean Annual Loans"
                st.dataframe(shown.sort_values(sort_col, ascending=False),
                             width="stretch", hide_index=True)
                fname = "subject_components_" + ctype.split()[0].lower()
                download_button_for_df(
                    comp_tbl, f"⬇ Download {ctype.lower()} table CSV",
                    f"{fname}{'_snapshot' if is_snapshot else ''}.csv", key="dl_comp",
                )

            # Chronological roll-up: individual date ranges are too fragmented to
            # compare, so periods are grouped to centuries.
            if ctype == "Chronological subdivision":
                st.divider()
                st.markdown("#### Chronological subdivisions by century")
                periods_all = compute_period_rollup(comp_long_all)
                if is_snapshot:
                    per = year_context(periods_all, "Period", cur_fy, prev_fy,
                                       float(circ_df[LOANS].sum()))
                    if not per.empty:
                        st.plotly_chart(make_snapshot_chart(per, "Period", "Loans",
                                                            f"Loans by Period — {cur_fy}"),
                                        width="stretch", key="chart_period_snap")
                else:
                    per = add_trend_context(
                        pivot_by_year(periods_all[periods_all["Loan Fiscal Year"]
                                                  .isin(selected_years)], "Period"),
                        fy_totals(circ_df))
                    per = per[["Period", *FY_COLS, *trend_cols()]]
                    st.plotly_chart(make_shift_chart(per, "Period", MOVER_COL,
                                                     "Chronological Periods — Trend"),
                                    width="stretch", key="chart_period_trend")
                st.dataframe(per, width="stretch", hide_index=True)

            # Head-term drill-down: which subdivisions travel with a given topic.
            st.divider()
            st.markdown("#### Drill into a head term")
            st.caption("Pick a head term to see every subdivision used with it — "
                       "which aspects, places, periods, and formats of that topic "
                       "are drawing loans.")
            heads = (comp_long[comp_long["Component Type"] == "Head term"]
                     .groupby("Term")[LOANS].sum().sort_values(ascending=False))
            head_pick = st.selectbox("Head term (ordered by loans)",
                                     heads.head(500).index.tolist(), key="comp_head")
            if head_pick:
                dd = comp_long[(comp_long["Head"] == head_pick)
                               & (comp_long["Component Type"] != "Head term")]
                dd = dd.drop_duplicates(["_row_id", "Component Type", "Term"])
                if dd.empty:
                    st.info(f"'{head_pick}' is only used without subdivisions here.")
                else:
                    drill = (dd.groupby(["Component Type", "Term"])
                             .agg(Loans=(LOANS, "sum"), Titles=("Title", "nunique"))
                             .reset_index())
                    type_order = {t: i for i, t in enumerate(COMPONENT_TYPES)}
                    drill = drill.sort_values(
                        ["Component Type", "Loans"], ascending=[True, False],
                        key=lambda c: c.map(type_order) if c.name == "Component Type" else c)
                    head_loans = int(heads.get(head_pick, 0))
                    st.caption(f"'{head_pick}': {head_loans:,} loans on records using it "
                               f"as a head term ({_fy_label()}).")
                    st.dataframe(drill, width="stretch", hide_index=True)
                    download_button_for_df(drill, "⬇ Download drill-down CSV",
                                           "subject_components_head_term_drilldown.csv",
                                           key="dl_comp_drill")

    # --- Subjects × LC ----------------------------------------------------------
    # Two questions, both phrased as "subject terms across LC":
    #   1. What are the popular terms *within* each class/subclass?
    #   2. Which terms show up *across* many of them (interdisciplinary pull)?
    # The level toggle runs the identical analysis at class or subclass depth.
    with tabs["Subjects × LC"]:
        st.subheader("Subject Terms Across LC Classes and Subclasses")
        st.caption(
            f"Loans totalled across the selected fiscal years "
            f"({_fy_label() or 'selected FYs'}). No trend fitting here — this is a "
            "'where does subject use sit' view, so it reads the same in snapshot "
            "and trend mode."
        )

        c_level, c_gran, c_topn = st.columns([1.1, 1.4, 1])
        with c_level:
            lc_level = st.radio(
                "LC level",
                list(LC_LEVELS),
                horizontal=False,
                key="subjlc_level",
                help="Class is the 21-bucket view (H, P, Q). Subclass is the "
                     "working view for collection decisions (HQ, PS, QA) but "
                     "splits the same loans across far more buckets.",
            )
        with c_gran:
            granularity = st.radio(
                "Subject granularity",
                ["Full headings", "Terms"],
                horizontal=False,
                key="subjlc_gran",
                help="Full headings keeps 'Politics and government--France' whole. "
                     "Terms splits on '--' so 'France' is counted once wherever it "
                     "appears — better for spotting terms shared between buckets.",
            )
        with c_topn:
            top_n_subj = st.number_input(
                "Terms to show", min_value=5, max_value=60, value=20, step=5,
                key="subjlc_topn",
            )

        spec = LC_LEVELS[lc_level]
        lc_col = spec["col"]
        noun, noun_plural = spec["noun"], spec["noun_plural"]
        count_label = f"LC {noun_plural.capitalize()}"
        pct_label = f"% in Top {noun.capitalize()}"

        with st.spinner(f"Cross-tabulating subjects against LC {noun_plural}…"):
            pairs_df = compute_subject_by_lc(circ_df, granularity, lc_level)

        unclassed = int((circ_df[lc_col].isna() | (circ_df[lc_col] == "")).sum())
        if unclassed:
            st.caption(
                f"⚠ {unclassed:,} row(s) had no parseable LC {noun} and are "
                "excluded from this tab. They still count in the other tabs."
            )

        if pairs_df.empty:
            st.info("No subject/LC pairs to show for the current selection.")
        else:
            breadth_df = compute_subject_breadth(pairs_df, lc_level)

            st.markdown(f"#### Popular terms within a {noun}")
            bucket_options = (
                pairs_df.groupby([lc_col, "LC Description"])["Loans"]
                .sum().reset_index().sort_values("Loans", ascending=False)
            )
            bucket_labels = {
                f"{row[lc_col]} — {row['LC Description']}": row[lc_col]
                for _, row in bucket_options.iterrows()
            }
            pick = st.selectbox(
                lc_level,
                [f"All {noun_plural} (side by side)"] + list(bucket_labels),
                key="subjlc_bucket",
            )

            if pick.startswith("All "):
                top_overall = (
                    pairs_df.groupby("Subject")["Loans"].sum()
                    .sort_values(ascending=False).head(int(top_n_subj)).index.tolist()
                )
                # A subclass matrix can run to 100+ columns; cap it so the heatmap
                # stays readable and let the table carry the long tail.
                heat_src = pairs_df
                n_buckets = pairs_df[lc_col].nunique()
                max_cols = 30
                if n_buckets > max_cols:
                    keep = (
                        pairs_df[pairs_df["Subject"].isin(top_overall)]
                        .groupby(lc_col)["Loans"].sum()
                        .nlargest(max_cols).index
                    )
                    heat_src = pairs_df[pairs_df[lc_col].isin(keep)]
                    st.caption(
                        f"Showing the {max_cols} busiest {noun_plural} of "
                        f"{n_buckets:,}. The table below has all of them."
                    )
                st.plotly_chart(
                    make_subject_lc_heatmap(
                        heat_src, top_overall,
                        f"Top {len(top_overall)} Subject "
                        f"{'Terms' if granularity == 'Terms' else 'Headings'} "
                        f"by {lc_level}",
                        level=lc_level,
                    ),
                    width="stretch",
                    key="chart_subjlc_heatmap",
                )
                st.caption(
                    "Darker cell = more loans. A row shaded in one column belongs "
                    f"to that {noun}; a row shaded across several is being pulled "
                    "from more than one part of the collection."
                )
            else:
                code = bucket_labels[pick]
                d_bucket = pairs_df[pairs_df[lc_col] == code].head(int(top_n_subj))
                st.plotly_chart(
                    make_snapshot_chart(
                        d_bucket, "Subject", "Loans",
                        f"Top Subjects — {pick}",
                        top_n=int(top_n_subj),
                    ),
                    width="stretch",
                    key="chart_subjlc_single_bucket",
                )

            pair_search = st.text_input(
                f"🔍 Search the subject/{noun} table",
                placeholder="e.g. 'Louisiana', 'women', 'public health'",
                key="subjlc_search",
            )
            is_all_buckets = pick.startswith("All ")
            picked_code = None if is_all_buckets else bucket_labels[pick]
            pair_display = pairs_df if is_all_buckets \
                else pairs_df[pairs_df[lc_col] == picked_code]
            if pair_search:
                pair_display = pair_display[
                    pair_display["Subject"].str.contains(pair_search, case=False, na=False)
                ]
            # Sort for reading and for export: within one bucket, straight loan
            # ranking; across all buckets, group by bucket first so the CSV opens
            # as one block per class/subclass rather than an interleaved list.
            if is_all_buckets:
                pair_display = pair_display.sort_values(
                    [lc_col, "Loans"], ascending=[True, False]
                )
            else:
                pair_display = pair_display.sort_values("Loans", ascending=False)
            st.dataframe(pair_display, width="stretch", hide_index=True)

            # The download follows what's on screen — pick a subclass above and
            # the CSV holds just that subclass's terms, named for it.
            if is_all_buckets and not pair_search:
                export_label = f"⬇ Download all {noun_plural} CSV"
                export_name = f"subject_by_lc_{noun}.csv"
            elif is_all_buckets:
                export_label = f"⬇ Download search results ({len(pair_display):,} rows)"
                export_name = f"subject_by_lc_{noun}_search.csv"
            else:
                export_label = f"⬇ Download {picked_code} terms ({len(pair_display):,} rows)"
                export_name = f"subject_terms_{picked_code}.csv"

            c_dl1, c_dl2 = st.columns(2)
            with c_dl1:
                download_button_for_df(
                    pair_display, export_label, export_name, key="dl_subj_lc",
                )
            with c_dl2:
                # Full table stays one click away whenever the view is narrowed.
                if not (is_all_buckets and not pair_search):
                    download_button_for_df(
                        pairs_df.sort_values([lc_col, "Loans"], ascending=[True, False]),
                        f"⬇ Download all {noun_plural} instead",
                        f"subject_by_lc_{noun}.csv",
                        key="dl_subj_lc_all",
                    )

            st.divider()
            st.markdown(f"#### Terms that cross the most {noun_plural}")
            st.caption(
                f"Ranked by how many distinct LC {noun_plural} a term appears in. "
                f"'{pct_label}' is the concentration check — a high number means "
                "the breadth is a long tail, a low number means the term is "
                "genuinely split across the collection. Useful for spotting "
                "interdisciplinary demand a single-bucket view would hide."
            )
            # Subclasses fragment the same loans across more buckets, so the
            # thresholds that make sense at class level are too strict here.
            default_min_buckets = 3 if lc_level == "LC Class" else 5
            c_minc, c_minl = st.columns(2)
            with c_minc:
                min_buckets = st.number_input(
                    f"Minimum LC {noun_plural}", min_value=1, max_value=50,
                    value=default_min_buckets, step=1,
                    key=f"subjlc_minbuckets_{lc_col}",
                )
            with c_minl:
                min_loans = st.number_input(
                    "Minimum total loans", min_value=0, value=10, step=5,
                    key="subjlc_minloans",
                )
            cross = breadth_df[
                (breadth_df[count_label] >= min_buckets)
                & (breadth_df["Loans"] >= min_loans)
            ]
            if cross.empty:
                st.info("No terms clear those thresholds. Try lowering them, or "
                        "switch granularity to Terms — full headings rarely repeat "
                        "across buckets.")
            else:
                st.plotly_chart(
                    make_snapshot_chart(
                        cross.head(int(top_n_subj)), "Subject", count_label,
                        f"Widest-Spanning Subject "
                        f"{'Terms' if granularity == 'Terms' else 'Headings'} "
                        f"(count of LC {noun_plural})",
                        top_n=int(top_n_subj),
                    ),
                    width="stretch",
                    key="chart_subjlc_breadth",
                )
                st.dataframe(cross, width="stretch", hide_index=True)
            download_button_for_df(
                breadth_df, "⬇ Download subject breadth CSV",
                f"subject_lc_{noun}_breadth.csv",
                key="dl_subj_breadth",
            )

    # --- Geographic Trends ------------------------------------------------------
    with tabs["Geographic"]:
        if is_snapshot:
            st.subheader(f"Geographic — {selected_years[0]} Snapshot")
            if snap_geo.empty:
                st.info("No geographic terms detected in this dataset.")
            else:
                c1, c2 = st.columns([1, 2])
                with c1:
                    st.markdown("**Loans by region**")
                    st.plotly_chart(
                        make_snapshot_chart(snap_region, "Region", "Loans",
                                            "By Region"),
                        width="stretch",
                    )
                with c2:
                    region_options = ["All regions"] + sorted(
                        snap_geo["Region"].dropna().unique().tolist()
                    )
                    region_choice = st.selectbox(
                        "Filter places by region",
                        region_options, key="geo_region_snap",
                    )
                    d = snap_geo if region_choice == "All regions" \
                        else snap_geo[snap_geo["Region"] == region_choice]
                    st.plotly_chart(
                        make_snapshot_chart(d, "Geography", "Loans",
                                            f"Top Places ({region_choice})",
                                            top_n=20),
                        width="stretch",
                    )
                search_geo = st.text_input(
                    "🔍 Search places",
                    placeholder="e.g. 'Louisiana', 'New Orleans', 'France'",
                    key="geo_search_snap",
                )
                display = snap_geo
                if search_geo:
                    display = display[display["Geography"].str.contains(
                        search_geo, case=False, na=False)]
                st.dataframe(display, width="stretch", hide_index=True)
                download_button_for_df(
                    snap_geo, "⬇ Download snapshot CSV",
                    "geographic_snapshot.csv",
                    key="dl_geo_snap",
                )
        else:
            st.subheader("Geographic Trends")
            if geo_df.empty:
                st.info("No geographic terms detected in this dataset.")
            else:
                c1, c2 = st.columns([1, 2])
                with c1:
                    st.markdown("**Region-level roll-up**")
                    st.plotly_chart(
                        make_shift_chart(
                            region_df, "Region", MOVER_COL,
                            "By Region",
                        ),
                        width="stretch",
                    )
                with c2:
                    region_options = ["All regions"] + sorted(
                        geo_df["Region"].dropna().unique().tolist()
                    )
                    region_choice = st.selectbox("Filter places by region",
                                                 region_options, key="geo_region")
                    d = geo_df if region_choice == "All regions" \
                        else geo_df[geo_df["Region"] == region_choice]
                    top_movers = top_risers_and_decliners(
                        d, MOVER_COL,
                        top_up=top_up, top_down=top_down,
                        baseline_col=_first_fy(), baseline_min=min_baseline_geo,
                    )
                    st.plotly_chart(
                        make_shift_chart(
                            top_movers, "Geography", MOVER_COL,
                            f"Places — Top Movers ({region_choice})",
                        ),
                        width="stretch",
                    )

                st.markdown("**Full place-level detail:**")
                search_geo = st.text_input(
                    "🔍 Search places",
                    placeholder="e.g. 'Louisiana', 'New Orleans', 'France'",
                    key="geo_search",
                )
                display = geo_df
                if search_geo:
                    display = display[display["Geography"].str.contains(
                        search_geo, case=False, na=False)]
                st.dataframe(
                    display.sort_values(MOVER_COL, ascending=False),
                    width="stretch", hide_index=True,
                )
                c1, c2 = st.columns(2)
                with c1:
                    download_button_for_df(
                        geo_df, "⬇ Download place-level shifts CSV",
                        "geographic_term_shifts.csv",
                        key="dl_geo",
                    )
                with c2:
                    download_button_for_df(
                        region_df, "⬇ Download region-level shifts CSV",
                        "geographic_region_shifts.csv",
                        key="dl_geo_r",
                    )
        render_name_variants(circ_df, "Place", key="dl_variants_geo")

    # --- Weeding ----------------------------------------------------------------
    with tabs["Weeding"]:
        st.subheader("Weeding Candidates (Usage Decay)")
        if is_snapshot:
            st.info(
                "**Weeding needs multi-year data.** The decay signal — meaningful "
                "early use followed by silence — only makes sense when at least "
                "one 'early' and one 'recent' fiscal year are available. Select "
                "2+ fiscal years above to enable this tab."
            )
        else:
            st.caption(
                "Titles with meaningful early-window use that went silent in the "
                "recent window. Recently published titles are protected from the list."
            )
            tier_counts = weeding_df["Weeding Tier"].value_counts().reindex(
                ["Strong", "Medium", "Weak"], fill_value=0
            )
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Strong tier", int(tier_counts["Strong"]))
            c2.metric("Medium tier", int(tier_counts["Medium"]))
            c3.metric("Weak tier", int(tier_counts["Weak"]))
            c4.metric("Total flagged", int(tier_counts.sum()))

            c1, c2 = st.columns(2)
            with c1:
                tier_filter = st.multiselect(
                    "Tier", ["Strong", "Medium", "Weak"], default=["Strong"],
                    key="weed_tier",
                )
            with c2:
                disc_filter = st.multiselect(
                    "Discipline", list(DISCIPLINE_ORDER), default=list(DISCIPLINE_ORDER),
                    key="weed_disc",
                )
            display = weeding_df[
                weeding_df["Weeding Tier"].isin(tier_filter)
                & weeding_df["Discipline"].isin(disc_filter)
            ]
            st.dataframe(display, width="stretch", hide_index=True)
            download_button_for_df(
                weeding_df, "⬇ Download weeding candidates CSV",
                "weeding_candidates.csv", key="dl_weed",
            )

    # --- Retention Criteria -----------------------------------------------------
    with tabs["Retention Criteria"]:
        st.subheader("Subject Retention Criteria")
        st.caption(
            "Which subject terms circulate steadily enough to protect in a weeding "
            "project. Each topical head term is scored on four tests over complete "
            "fiscal years: used every year, a floor on its weakest year, low "
            "year-to-year swing (CV), and not steadily losing share of circulation. "
            "Each record counts once per head term. This tab picks its own years, "
            "independent of the selection above."
        )
        partial = detect_partial_years(circ_full)
        complete = [y for y in all_years if y not in partial]
        ret_years = st.multiselect(
            "Fiscal years to score (complete years only recommended)",
            options=all_years, default=complete, key="ret_years",
            help="Years below half the median year's loans are flagged as partial "
                 "and left out by default; a partial year looks like a collapse "
                 "in every term.",
        )
        if partial:
            st.caption("⚠️ Partial year left out by default: " + ", ".join(
                f"{y} ({int(circ_full.loc[circ_full['Loan Fiscal Year'] == y, LOANS].sum()):,} loans)"
                for y in partial))
        ret_years = sorted(ret_years)
        if len(ret_years) < 3:
            st.info("Pick at least 3 fiscal years. Consistency can't be judged "
                    "from fewer.")
        else:
            with st.expander("Thresholds", expanded=False):
                preset = st.radio("Start from", list(RETENTION_PRESETS),
                                  index=1, horizontal=True, key="ret_preset",
                                  help="Sets the Core tests. Supporting is always "
                                       "the next step looser.")
                pm, pcv, ptr = RETENTION_PRESETS[preset]
                c1, c2, c3 = st.columns(3)
                core_min = c1.number_input("Core: min loans in weakest year", 1, 500,
                                           pm, key=f"ret_cm_{preset}")
                core_cv = c2.number_input("Core: max CV", 0.05, 2.0, pcv, 0.05,
                                          key=f"ret_cc_{preset}")
                core_tr = c3.number_input("Core: min share trend (%/yr)", -100.0,
                                          100.0, ptr, 1.0, key=f"ret_ct_{preset}")
                c1, c2, c3 = st.columns(3)
                sup_min = c1.number_input("Supporting: min loans in weakest year",
                                          1, 500, RETENTION_DEFAULTS["sup_min"],
                                          key="ret_sm")
                sup_cv = c2.number_input("Supporting: max CV", 0.05, 2.0,
                                         RETENTION_DEFAULTS["sup_cv"], 0.05,
                                         key="ret_sc")
                sup_tr = c3.number_input("Supporting: min share trend (%/yr)",
                                         -100.0, 100.0,
                                         RETENTION_DEFAULTS["sup_trend"], 1.0,
                                         key="ret_st")
                c1, c2, _ = st.columns(3)
                umb_n = c1.number_input("Umbrella: min distinct headings", 10, 5000,
                                        RETENTION_DEFAULTS["umbrella"], key="ret_um",
                                        help="Head terms this broad (United States, "
                                             "France) are applied by subdivision.")
                sub_min = c2.number_input("Umbrella subdivisions: min loans in "
                                          "weakest year", 1, 500,
                                          RETENTION_DEFAULTS["sub_min"], key="ret_sub")
            settings = {"core_min": core_min, "core_cv": core_cv,
                        "core_trend": core_tr, "sup_min": sup_min, "sup_cv": sup_cv,
                        "sup_trend": sup_tr, "umbrella": umb_n, "sub_min": sub_min}

            with st.spinner("Scoring subject terms…"):
                ret_long = compute_retention_long(circ_full, ENGINE_VERSION)
                base = compute_retention_base(ret_long, circ_full, tuple(ret_years),
                                              ENGINE_VERSION)
            ht, sub, gt = assign_retention_tiers(base, settings)
            n_years = len(ret_years)
            counts = ht["Tier"].value_counts().reindex(TIER_ORDER, fill_value=0)
            loans_by_tier = ht.groupby("Tier")["Total Loans"].sum()
            all_loans = max(int(ht["Total Loans"].sum()), 1)

            st.markdown(f"#### {ret_years[0]} → {ret_years[-1]} · "
                        f"{len(ht):,} topical head terms")
            cols = st.columns(4)
            help_txt = {
                "Core": "Passes all four Core tests. Retain unless condition, "
                        "duplication or a superseded edition says otherwise.",
                "Supporting": "Passes the looser tests. Retain items in these "
                              "subjects that circulated in the window.",
                "Review": f"Used all {n_years} years but uneven or declining. "
                          "Send to the subject liaison.",
                "Not a criterion": f"Missing from at least one year. Leave to "
                                   "item-level weeding criteria.",
            }
            for col, t in zip(cols, TIER_ORDER):
                col.metric(t, f"{int(counts[t]):,}",
                           f"{loans_by_tier.get(t, 0) / all_loans:.0%} of loans",
                           delta_color="off", help=help_txt[t])

            st.markdown("**How the threshold choice changes the list**")
            sens = retention_sensitivity(base, settings)
            gen_n = int((ht["Tier"].isin(["Core", "Supporting"])).sum())
            st.dataframe(sens, width="stretch", hide_index=True)
            st.caption(f"Core + Supporting at the current settings: {gen_n:,} head "
                       "terms. Terms that pass Strict are the safest core; the "
                       "gap between rows is where the committee's judgment matters.")

            st.markdown("#### Head terms")
            c1, c2, c3 = st.columns([2, 2, 2])
            tier_f = c1.multiselect("Tier", TIER_ORDER, default=["Core"],
                                    key="ret_tier")
            disc_f = c2.multiselect("Discipline", list(DISCIPLINE_ORDER),
                                    default=list(DISCIPLINE_ORDER), key="ret_disc")
            q = c3.text_input("Search head terms", key="ret_q")
            view = ht[ht["Tier"].isin(tier_f) & ht["Discipline"].isin(disc_f)]
            if q:
                view = view[view["Head term"].str.contains(q, case=False, regex=False)]
            st.dataframe(view, width="stretch", hide_index=True,
                         column_config={"CV": st.column_config.NumberColumn(format="%.2f")})
            st.caption(f"{len(view):,} shown. 'Umbrella' marks head terms with at "
                       f"least {umb_n} distinct headings; apply those by their "
                       "subdivided headings (below), not whole.")

            st.markdown("#### Subdivided headings with steady use")
            st.caption("Every subdivided heading in the collection, under any main "
                       "heading, that had loans in every year, at least "
                       f"{sub_min} in the slowest year, CV ≤ {core_cv:.2f} and share "
                       f"trend ≥ {core_tr:g}%/yr, ranked by total loans (each "
                       "record counts once per heading). Coverage says what each "
                       "one adds to the main-heading list above.")
            cov_help = {
                "Criterion (umbrella)": "Main heading is Core but too broad to "
                    "protect whole, so this heading is the retention criterion.",
                "Covered by Core main heading": "Already protected because its "
                    "main heading is Core.",
                "Adds protection": "Main heading isn't Core (or is a genre term), "
                    "so this heading catches steady use the main-heading list "
                    "would miss.",
            }
            cov_counts = sub["Coverage"].value_counts().reindex(
                SUBDIVIDED_COVERAGE, fill_value=0)
            for col, c in zip(st.columns(3), SUBDIVIDED_COVERAGE):
                col.metric(c, f"{int(cov_counts[c]):,}", help=cov_help[c])

            umb = ht.loc[(ht["Tier"] == "Core") & (ht["Umbrella"] == "Umbrella"),
                         "Head term"].tolist()
            others = sorted(set(sub["Main heading"].dropna()) - set(umb))
            c1, c2, c3, c4 = st.columns([2, 2, 2, 1])
            cov_f = c1.multiselect("Coverage", SUBDIVIDED_COVERAGE,
                                   default=SUBDIVIDED_COVERAGE, key="ret_cov")
            main_f = c2.selectbox("Main heading", ["All main headings"] + umb + others,
                                  key="ret_main",
                                  help="Umbrella main headings are listed first.")
            disc_f2 = c3.multiselect("Discipline", list(DISCIPLINE_ORDER),
                                     default=list(DISCIPLINE_ORDER), key="ret_sub_disc")
            show_n = c4.number_input("Show", 10, 10000, 50, 10, key="ret_sub_n")
            view = sub[sub["Coverage"].isin(cov_f) & sub["Discipline"].isin(disc_f2)]
            if main_f != "All main headings":
                view = view[view["Main heading"] == main_f]
                if main_f in umb:
                    n_h = int(ht.loc[ht["Head term"] == main_f,
                                     "Distinct Headings"].iloc[0])
                    st.caption(f"{len(view):,} of {n_h:,} headings under "
                               f"**{main_f}** have steady use.")
            st.caption(f"{len(view):,} match; showing the top "
                       f"{min(len(view), int(show_n)):,} by loans. Rank is the "
                       "position among all steady subdivided headings.")
            st.dataframe(view.head(int(show_n)), width="stretch", hide_index=True,
                         column_config={"CV": st.column_config.NumberColumn(
                             format="%.2f")})
            none_pass = [t for t in umb if t not in set(sub["Main heading"])]
            if none_pass:
                st.caption("Umbrella main headings with no steady subdivided heading: "
                           + ", ".join(none_pass) + ". Use item-level use for these.")

            st.markdown("#### Balance across disciplines")
            disc = retention_by_discipline(ht)
            fig = go.Figure()
            fig.add_bar(y=disc["Discipline"], x=disc["Share of Loans (%)"],
                        name="Share of loans", orientation="h", marker_color="#7A847F")
            fig.add_bar(y=disc["Discipline"], x=disc["Share of Core Terms (%)"],
                        name="Share of Core terms", orientation="h",
                        marker_color=TIER_COLORS["Core"])
            fig.update_layout(barmode="group", height=320, xaxis_title="%",
                              yaxis=dict(autorange="reversed"),
                              margin=dict(l=10, r=10, t=10, b=10),
                              legend=dict(orientation="h", y=1.12))
            st.plotly_chart(fig, width="stretch")
            st.caption("A discipline with a much smaller share of Core terms than of "
                       "loans (often the sciences, whose print use is thin and "
                       "scattered) needs other retention criteria: currency, e-book "
                       "availability, program needs.")

            st.markdown("#### Genre and form terms")
            if gt.empty:
                st.caption("No genre/form terms found.")
            else:
                gp = int((gt["Passes Core Tests"] == "Yes").sum())
                st.caption(f"{gp:,} genre/form terms pass the Core tests. Scored "
                           "separately because genre terms sit mostly on newer "
                           "records; treat any genre rule as its own decision. "
                           f"{base['av_terms']:,} film/video headings were set aside.")
                st.dataframe(gt[gt["Years Used"] >= 1], width="stretch",
                             hide_index=True)

            st.markdown("#### Export")
            c1, c2, c3 = st.columns(3)
            with c1:
                st.download_button(
                    "⬇ Criteria workbook (.xlsx)",
                    data=compute_retention_workbook(ht, sub, gt, tuple(ret_years),
                                                    tuple(sorted(settings.items())),
                                                    ENGINE_VERSION),
                    file_name="subject_retention_criteria.xlsx",
                    mime="application/vnd.openxmlformats-officedocument."
                         "spreadsheetml.sheet", key="dl_ret_xlsx",
                    help="Head terms, subdivided headings with steady use, and "
                         "genre terms. Tiers are formulas tied to a Settings sheet.")
            with c2:
                download_button_for_df(ht, "⬇ Head terms CSV",
                                       "retention_head_terms.csv", key="dl_ret_ht")
            with c3:
                download_button_for_df(sub, "⬇ Subdivided headings CSV",
                                       "retention_subdivided_headings.csv",
                                       key="dl_ret_sub")
            st.caption("To apply: match a weeding candidate list against these terms. "
                       "Core main heading, or a subdivided heading marked Criterion "
                       "(umbrella) → retain; Supporting "
                       "and the item circulated in the window → retain; Review → "
                       "liaison; otherwise use your standard criteria.")

    # --- E-Book Candidates ------------------------------------------------------
    with tabs["E-Book Candidates"]:
        st.subheader("E-Book Purchase Candidates")
        if is_snapshot:
            st.caption(
                f"Ranked by loans in {cur_fy}. The rationale also looks at the rest "
                "of the upload: how many fiscal years each title circulated in, "
                f"and{' how ' + cur_fy + ' compares with ' + prev_fy if prev_fy else ''} "
                "whether demand is new."
            )
        else:
            st.caption(
                f"Ranked by total loans across {_fy_label()}, with a rationale keyed "
                "to whether demand is sustained (loans in 3+ FYs) and/or rising "
                "(recent > early)."
            )
        if ebook_df is not None and not ebook_df.empty:
            st.dataframe(ebook_df, width="stretch", hide_index=True)
            download_button_for_df(
                ebook_df, "⬇ Download e-book candidates CSV",
                "ebook_purchase_candidates.csv",
                key="dl_ebook",
            )
        else:
            st.info("No e-book candidates for the current selection.")

    # --- Holdings weeding (conditional) -----------------------------------------
    if holdings_weed_df is not None:
        with tabs["Holdings Weeding"]:
            st.subheader("Holdings-Based Weeding: % Uncirculated by LC Subclass")
            st.caption(
                "Requires the holdings CSV. Subclasses ranked by the share of "
                "items that had zero loans across the whole fiscal-year window."
            )
            min_holdings = st.slider(
                "Minimum holdings per subclass",
                10, 500, 150, key="holdings_min",
            )
            top_display = st.slider(
                "How many subclasses to chart",
                5, 30, 15, key="holdings_top",
            )
            top = (
                holdings_weed_df[holdings_weed_df["Total_Holdings"] >= min_holdings]
                .sort_values("Percent_Uncirculated", ascending=False)
                .head(top_display)
            )
            fig = go.Figure(go.Bar(
                y=top["Description"],
                x=top["Percent_Uncirculated"],
                orientation="h",
                marker=dict(color=NEG_COLOR),
                text=[f"{v:.1f}%" for v in top["Percent_Uncirculated"]],
                textposition="outside",
            ))
            fig.add_vline(x=50, line_dash="dot", line_color="#777")
            fig.add_vline(x=70, line_dash="dash", line_color="#333",
                           annotation_text="High-priority (70%)",
                           annotation_position="top")
            fig.update_layout(
                title=f"Highest % Uncirculated (min {min_holdings} holdings)",
                xaxis=dict(title="% of Holdings with Zero Loans",
                           range=[0, 100], gridcolor="#eee"),
                yaxis=dict(title="", automargin=True),
                plot_bgcolor="white",
                height=max(400, 32 * len(top) + 120),
                margin=dict(l=0, r=60, t=60, b=50),
                showlegend=False,
            )
            fig.update_yaxes(autorange="reversed")
            st.plotly_chart(fig, width="stretch")

            st.markdown("**Full subclass-level uncirculated stats:**")
            st.dataframe(
                holdings_weed_df.sort_values(
                    ["Discipline", "Percent_Uncirculated"], ascending=[True, False]
                ),
                width="stretch", hide_index=True,
            )
            download_button_for_df(
                holdings_weed_df, "⬇ Download uncirculated-by-subclass CSV",
                "uncirculated_by_subclass.csv",
                key="dl_holdings",
            )

    # --- Guide ------------------------------------------------------------------
    with tabs["📘 Guide"]:
        st.markdown(DECISION_GUIDE)
        st.download_button(
            "⬇ Download guide (Markdown)",
            data=DECISION_GUIDE.encode("utf-8"),
            file_name="DECISION_GUIDE.md",
            mime="text/markdown",
            key="dl_guide",
        )


# ===========================================================================
# 4. DECISION GUIDE (shown in the Guide tab)
# ===========================================================================

DECISION_GUIDE = r"""
# Using the Collection Trend Analysis for Decisions

A short guide to reading what the tool produces and turning it into
weeding, purchasing, and collection-strategy calls.

---

## Two modes: aggregate vs. individual year

The fiscal-year multi-select at the top of the dashboard is the most
important control on the page.

- **Aggregate (2+ years selected)** — the tool fits a linear trend
  across every year you pick. Use this for anything long-term: annual
  reviews, five-year subscription decisions, weeding priorities,
  strategic collection statements. This is the default and the mode
  most decisions should live in.
- **Individual year (1 year selected)** — switches to a snapshot view.
  Use this to spot-check a single year, understand what a particular
  spike or dip looked like, brief a new liaison on where use is
  currently concentrated, or sanity-check the trend view. Snapshot
  tables still use the rest of the upload for context: each row shows
  its share of the year's loans, loans per title, the prior fiscal
  year's loans and % change, and how the year compares with the
  average of every other year in the file. The Overview adds how
  concentrated use was (share of loans from the top 10% of titles,
  share of titles borrowed once), the biggest LC subclass moves from
  the prior year, and the age of what was borrowed.

A common workflow: run the aggregate view first to find a signal
(e.g., "M – Music is trending down 30%"), then flip to snapshot on the
most recent year to see what use in Music actually looks like today.

**Rule of thumb:** decisions with multi-year consequences want the
aggregate view; the snapshot is for context and communication.

---

## Reading the trend metric

Every "% change" in aggregate mode is a **cumulative trend fit** — a
line drawn through all the year totals — expressed as a percentage of
the first-year baseline. Two columns matter:

- **Cumulative % Change (trend)** — the direction and rough
  magnitude of the movement across the whole window.
- **Trend R²** — how well the straight line actually fits. Values
  close to 1.0 mean the years genuinely trend in a smooth line;
  values near 0 mean the years bounce around and the "trend" is
  fitting noise.

**The confidence rule:** trust the direction when R² ≥ 0.5. Below
that, treat the % change as directional guidance rather than a
finding. A subject at "+180% trend, R² 0.05" almost always means one
big year, not a trajectory — flip to snapshot mode to see the actual
year-by-year values before acting on it.

**Trend Confidence** spells the rule out in every table:
"Consistent" (R² ≥ 0.5), "Noisy" (below), "Flat" (no change), or
"2 FYs only" (two points always fit a line, so there's no check). The
sidebar's **Trend options** can hide Noisy rows from the ranked charts;
tables always keep them.

**% Change vs. Overall Circ (trend)** runs the same trend on each
row's *share* of total loans. When print circulation as a whole is
falling (or rising), every subject moves with it; this column removes
that tide. A subject at −20% raw but ~0% here fell exactly as much as
everything else — it isn't losing ground. A subject at −5% raw but
−25% here is losing ground faster than the collection. Switch the
charts to rank by it under **Trend options → Share of overall
circulation**. The Overview shows the overall trend at the top so you
always know which way the tide ran.

Endpoint % Change is also in every table, next to the trend. Use it
as a sanity check: when trend and endpoint agree, confidence is
high; when they disagree meaningfully, the interior years are doing
the work, and it's worth looking at the raw FY columns to see what
happened.

---

## Working through each tab

### LC Class

**What it tells you:** which broad areas of the collection are
growing or shrinking in use.

**When to use it:** to open a liaison meeting. "K – Law is up 26%,
R – Medicine is down 64%" is a five-second story that leads directly
into "what should we do about it?"

**How to act on it:**
- A large decline with high R² is a real signal — worth a
  conversation about e-resource migration, curriculum shift, or
  whether the print collection is still serving the discipline.
- A large increase is a signal that the discipline may need
  more selection attention.
- Discipline-level views (Humanities / Social Sciences / Sciences)
  are useful for showing subject librarians their own scope.

### LC Subclass

**What it tells you:** the same story at the resolution where
selection actually happens (PS – American Literature, QA – Mathematics,
KF – US Law).

**When to use it:** when the LC Class signal is interesting enough to
zoom in. If R (Medicine) is down at the class level, the subclass
view tells you whether that's RA (Public Health), RC (Internal
Medicine), or RT (Nursing) — three different weeding, purchasing,
and licensing conversations.

**How to act on it:**
- Subclasses in steep decline with high R² are strong candidates for
  weeding review and package-cancellation conversations.
- Steep risers deserve budget attention — is selection keeping up?
- Cross-reference with the Weeding tab for specific titles.

### Subject Headings

**What it tells you:** what your users are actually researching, at
the resolution of full LC subject strings. "Politics and government
--United States" stays distinct from "Politics and government--France"
so you're not muddling two different trends.

**When to use it:** for course-alignment conversations with liaisons,
new-program planning, and identifying emerging areas the selection
policy might not have caught up with.

**How to act on it:**
- Risers with high R² and a meaningful baseline (25+ loans in the
  first year) are candidates for selection focus.
- Decliners are worth an interpretive conversation: is this a course
  that stopped running, a faculty retirement, a discipline moving
  online, or a real drop in interest?
- The search box is the fastest way to check a specific topic before
  a curriculum-committee meeting.
- Before acting on a big riser or decliner, open **🔎 possible heading
  variants**. If a heading appears there with a "Match in data," the
  topic's use is split between an old LC heading and its replacement:
  a retired heading "declining" while its replacement "rises" is
  recataloging, not a change in interest. Read the two rows together,
  and pass the list to cataloging — each row is a set of records whose
  headings may need updating.
- Capitalization, character-encoding, and place-name differences are
  already merged; the **🔗 variants counted together** expander shows
  exactly what was combined.

### Subject Components

**What it tells you:** what kinds of topics, places, periods, and
formats are in use, with each part of a heading counted on its own.
"African Americans--Civil rights--Louisiana--History--20th century"
contributes to the head term *African Americans*, the topical
subdivisions *Civil rights* and *History*, the geographic subdivision
*Louisiana*, and the chronological subdivision *20th century*.

**How components are identified:** the export doesn't keep MARC
subfield codes, so the first part is the head term; recognized
places are geographic; dates, date ranges, and "century" are
chronological; common LC form subdivisions (Biography, Juvenile
literature, Periodicals, Fiction, Textbooks, …) are form; everything
else is topical. "History" counts as topical, as in LC practice. A
rare form subdivision the list doesn't know is counted as topical.

**When to use it:**
- **Head terms** for the broadest topic picture, without the
  fragmentation of full strings.
- **Form subdivisions** for format demand: rising *Juvenile
  literature* or *Textbooks* is a selection-policy question, and
  falling *Periodicals* or *Statistics* may be format migration.
- **Chronological subdivisions** for which historical periods users
  study. The century roll-up files "1945-1989" and "20th century"
  together, and "Civil War, 1861-1865" under the 19th century, so
  periods can be compared. Terms without a year land in "Other /
  undated".
- **Drill into a head term** to see which aspects, places, periods,
  and formats of one topic draw the loans — useful before a
  liaison or curriculum conversation about that topic.

### Geographic

**What it tells you:** which places and regions your users are
studying, and how that's shifting.

**When to use it:** for area-studies conversations, diversity and
inclusion audits of collection focus, and connecting collection use
to institutional strategic priorities (regional partnerships,
research center focus areas).

**How to act on it:**
- Region-level chart for the high-altitude story: which world
  regions are your users engaging with?
- Place-level for specific investigations. Variant forms of the same
  place ("New Orleans", "New Orleans (La.)", "Louisiana--New Orleans")
  are already counted together; open the 🔗 variants expander to see
  exactly which forms were merged. Ambiguous bare names ("New York",
  "Washington", "Portland") are left separate — if one of those moves
  sharply, check the records before reading it as a trend.
- Steep rises in a specific region often correlate with a new faculty
  hire, new program, or shifting current events.

### Weeding Candidates

**What it tells you:** titles with meaningful early use that went
silent in the recent window, tiered by how substantial the early use
was.

**How to act on it:**
- **Start with the Strong tier.** These are titles that had real
  demand and stopped — the conversation is "what changed?" (course
  ended, faculty left, format migration) more than "should we
  weed?"
- **Medium tier** for periodic review — good to scan discipline-by-
  discipline once a year.
- **Weak tier** is a scanning list, not an action list. Volume there
  says more about how big your collection is than about specific
  weeding priorities.
- **The publication-year gate** protects recent items (default: last
  5 years). If a Strong-tier title is a recent publication that
  hasn't circulated, dig in — it might be a cataloging or shelving
  issue rather than lack of interest.
- Always cross-reference with course reserves, faculty publications,
  and ILL patterns before weeding anything.

### Retention Criteria

**What it tells you:** which subject terms have steady enough use to
serve as retention criteria in a weeding project. Consistency matters
more than volume: a term with 40 loans every year is a safer criterion
than one with 300 loans in a single year.

**The four tests** (Core defaults in brackets), over complete years:
1. Used in every year of the window.
2. At least N loans in its weakest year [10]. A floor, not an average.
3. CV, the standard deviation of yearly loans divided by their mean,
   at most X [0.40], so a one-year spike doesn't qualify.
4. Share-of-circulation trend at least Y %/yr [−10], so a term that is
   steadily losing ground doesn't qualify just because it started big.

Supporting uses looser limits [5 · 0.50 · −15]. Review terms were used
every year but fail both. "Not a criterion" terms missed a year.

**How to act on it:**
- Core term on the record (or a passing umbrella subdivision) → retain,
  unless condition, duplication or a superseded edition says otherwise.
- Supporting term and the item circulated in the window → retain.
- Review term → send to the subject liaison with the five-year figures.
- Otherwise → your standard item-level criteria.
- **Subdivided headings with steady use** lists every subdivided
  heading in the collection that had loans every year, a floor on its
  slowest year, and CV and trend within the Core limits, ranked by total
  loans. Its Coverage column says what each one adds:
  - *Criterion (umbrella)*: the main heading (United States, Women) is
    Core but too broad to protect whole, so protect these subdivided
    headings instead. Filter Coverage to this value for the list.
  - *Covered by Core main heading*: already protected.
  - *Adds protection*: the main heading isn't Core, so this heading
    catches steady use the main-heading list would miss. Worth deciding
    as a group whether these become criteria too.
  Pick a main heading to see just its subdivided headings.
- Check the discipline balance. If a discipline's share of Core terms
  is well below its share of loans (often the sciences), use other
  criteria there: currency, e-book availability, program needs.
- Keep a standing rule for local and regional subjects regardless of
  circulation.
- Compare the presets before choosing. Terms that pass Strict are the
  safest core; the gap between Strict and Generous is where the
  committee's judgment matters.

**Limits:** the scoring sees print circulation only. A subject losing
share may be moving to e-books, and a Core subject can still hold
copies nobody borrows, so item-level data should still drive individual
decisions.

### E-Book Candidates

**What it tells you:** high-use print titles where a digital license
might improve access.

**How to act on it:**
- The rationale column tells you which kind of case each title
  makes: sustained + rising (highest priority), sustained (steady
  demand for multi-user access), rising (recent pressure), or
  historical volume (worth investigating format).
- Check availability and licensing terms; not everything is
  available as an academic-license e-book.
- Look for course-reserve overlap — that's where multi-user
  simultaneous access has the biggest impact.

### Holdings Weeding

**What it tells you (when a holdings file is uploaded):** LC
subclasses with the highest share of items that never circulated
across the whole window.

**How to act on it:**
- 70%+ uncirculated is a real concentration worth investigating.
- Use it as the entry point for a physical shelf-shift conversation,
  not as a "weed everything here" recommendation. High uncirculated
  rates in a small collection can be intentional (reference,
  archival, uniquely local material).

---

## The annual rhythm

**Once the tool becomes annual, here's a working cadence:**

**When new fiscal-year data arrives:**
1. Run the aggregate view over the full available window. Capture
   the highest-R² risers and decliners at the class and subclass
   levels as a starting brief.
2. Flip to snapshot on the most recent year. Confirm the biggest
   movers make sense in context.
3. Export the CSVs into the shared folder for liaisons to browse.
4. Schedule liaison conversations on the strongest signals before
   proposing action.

**Before renewal-decision windows:**
1. Aggregate over the last 3–4 years to see sustained trajectories.
2. Flag subclasses with high-R² sustained decline for e-package
   review.
3. Cross-reference with vendor cost-per-use where you have it.

**Before weeding projects:**
1. Aggregate over all available years.
2. Filter Weeding tab to Strong tier + target discipline.
3. Cross-reference with holdings if uploaded.
4. Walk the list with the subject liaison before any physical
   review.

**Before purchasing conversations:**
1. Aggregate to identify high-R² risers.
2. E-Book Candidates for high-demand format migration.
3. Subject Headings for emerging topics that may need new
   selection focus.

---

## What the tool doesn't tell you

Worth naming, because it saves arguments later:

- **Reasons.** The tool shows what changed, not why. A subject
  declining could mean the discipline moved online, a course was
  cancelled, a faculty member retired, or the topic genuinely
  cooled. That's a conversation with the liaison, not a data
  question.
- **Impact.** A high-loan title isn't necessarily high-value; a
  low-loan title isn't necessarily low-value. Circulation is one
  signal among several.
- **Format substitution.** A print subclass declining while its
  e-book equivalent surges is format migration, not disinterest.
  The tool sees print only.
- **Comparators.** The tool tells you what your collection looks
  like; it doesn't tell you whether that matches peer institutions
  or national norms.

Use the tool to find the signals worth talking about, then bring
the conversation to the people who can interpret them.
"""


# ===========================================================================
# 5. ENTRY POINT
# ===========================================================================

def _running_in_streamlit() -> bool:
    try:
        from streamlit.runtime import exists
        return exists()
    except Exception:
        return False


if __name__ == "__main__":
    if _running_in_streamlit():
        run_dashboard()
    else:
        cli_main()
