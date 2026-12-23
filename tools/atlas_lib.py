"""Shared helpers for a conference authors atlas (the same file in every atlas).

Words used here:
- *programme file*: one text file per workshop in data/programs/, copied by
  hand from the programme page of that workshop (see data/programs/README.md).
- *item*: one line of a programme: a paper, an industry paper, a demonstration, a poster, a
  journal paper, a keynote, an invited talk, another talk, a panel, or a session with its chair(s).
- *person*: one real human. Workshop papers are often not in dblp, so a
  person is found by the name. The build joins spellings of one name ("R. Brayton",
  "Robert K. Brayton") and the file data/people.yaml holds our own checked
  decisions on top of that.
"""
import functools
import json
import os
import pathlib
import re
import unicodedata

import yaml

REPO = pathlib.Path(__file__).resolve().parent.parent
# A workshop that is always held inside a conference has no repository of its own: it lives in a
# sub-folder of that conference's repository, for example ulsi/ in the ISMVL atlas, with its data in
# ulsi/data/ and its page in docs/ulsi/. Run the tools with ATLAS_SUB=ulsi to build it.
SUB = os.environ.get("ATLAS_SUB", "").strip("/")
ROOT = REPO / SUB if SUB else REPO
DOCS = REPO / "docs" / SUB if SUB else REPO / "docs"
DATA = ROOT / "data"
PROGRAMS = DATA / "programs"
CONFIDENCE = ("high", "medium", "low")
# Kinds of items. The first group is joint work: it joins its authors with lines, and every kind is
# counted apart.
#   paper    a research paper of the conference
#   industry a paper of the industry part of the conference ("Industry Track", "Industrial Session")
#   demo     a demonstration ("System Demonstrations", "Live Demonstration: ...")
#   poster   a poster (a poster session, interactive presentations, late breaking results, a PhD forum)
#   journal  a paper of a journal that was presented at the conference (TRETS at FPL, TACL at ACL): it is
#            counted here only, never also as a paper of the conference
# The talks are items of the programme that are not papers: they count separately and never
# change the paper numbers. "session" is not a talk: it only records who chaired it.
WORK_KINDS = ("paper", "industry", "demo", "poster", "journal")
TALK_KINDS = ("keynote", "invited", "talk", "panel")
ROLE_KINDS = ("session",)
KINDS = WORK_KINDS + TALK_KINDS + ROLE_KINDS
# A line without "@" is a paper, unless the title of its session (or its own title) says what it is.
# Only wordings that leave no doubt are here; what one conference calls its sessions is written in
# data/atlas.yaml (field "kinds", see kind_rules).
# ("Poster Session 2", "IP3 Interactive Presentations", "Late Breaking Results", "PhD Forum").
POSTER_SESSION = re.compile(r"poster|interactive presentation|late[- ]breaking|\bph\.?\s?d\.?\s?forum|\bphdf\b", re.I)
SESSION_KIND = (
    ("demo", re.compile(r"^(session \w+: )?((system|live|tool|software|research) )?(demos?|demonstrations?)( (session|track|papers|night))?( \d+)?$", re.I)),
    ("industry", re.compile(r"\bindustry (track|papers|session)\b|\bindustrial (track|papers|session)\b", re.I)),
    ("journal", re.compile(r"\bjournal[- ](track|first)\b", re.I)),
    ("poster", POSTER_SESSION),
)
TITLE_KIND = (
    ("demo", re.compile(r"^\W*(\w+ ){0,3}demo( abstract| paper)?\W*:|^\W*(live )?demonstration\W*:|^\W*live demonstration\b|\((live )?demo(nstration)?( abstract| paper| presentation)?\)\W*$", re.I)),
    ("poster", re.compile(r"\(poster( only| paper| abstract)?\)\W*$", re.I)),
    ("journal", re.compile(r"\(journal[- ]first( paper| abstract)?\)\W*$", re.I)),
)
PARTICLES = {"de", "da", "di", "van", "von", "der", "den", "del", "la", "le", "du", "dos"}
SUFFIXES = {"jr", "junior"}


def load_yaml(path, default):
    if not path.exists():
        return default
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    return default if data is None else data


def workshops():
    return load_yaml(DATA / "workshops.yaml", [])


CONFIG_FIELDS = ("id", "short", "name", "edition_word", "repo", "site", "intro", "gaps", "talks_note")


def config():
    """Settings of this atlas (data/atlas.yaml): its id, short and full name, links, texts."""
    cfg = load_yaml(DATA / "atlas.yaml", {})
    missing = [f for f in CONFIG_FIELDS if f not in cfg]
    if missing:
        raise SystemExit("data/atlas.yaml has no field(s): " + ", ".join(missing))
    return cfg


@functools.lru_cache(maxsize=None)        # the same names come again and again
def fold(text):
    """Lower case, no accents, only letters and spaces: 'Fišer' -> 'fiser', 'J.-H.' -> 'j h'."""
    text = unicodedata.normalize("NFKD", text)
    text = "".join(c for c in text if not unicodedata.combining(c))
    text = text.replace("ß", "ss").replace("ø", "o").replace("ł", "l").replace("æ", "ae")
    text = re.sub(r"[^a-zA-Z ]+", " ", text).lower()
    return re.sub(r"\s+", " ", text).strip()


def title_key(title):
    """Title for finding duplicates: no accents, no punctuation, digits kept."""
    t = unicodedata.normalize("NFKD", title)
    t = "".join(c for c in t if not unicodedata.combining(c)).lower()
    return re.sub(r"[^a-z0-9]+", " ", t).strip()


def name_parts(name):
    """Split a name into (given names, surname), folded.

    'Jie-Hong Roland Jiang' -> (['jie', 'hong', 'roland'], 'jiang').
    Particles stay with the surname: 'Giovanni De Micheli' -> (['giovanni'], 'de micheli').
    'Jr.' / 'Junior' at the end is dropped: 'Leomar Da Rosa Jr.' -> (['leomar'], 'da rosa').
    Nicknames in brackets are dropped: 'Joey (Yizhou) Lin' -> (['joey'], 'lin').
    """
    name = re.sub(r"\([^)]*\)", " ", name)
    raw = [w for w in re.split(r"[\s,]+", name) if fold(w)]
    while len(raw) > 1 and fold(raw[-1]) in SUFFIXES:
        raw.pop()
    if not raw:
        return [], ""
    # the last word is the surname, hyphen and all: 'Marek-Sadowska' -> 'marek sadowska'
    sur = [fold(raw[-1])]
    given = fold(" ".join(raw[:-1])).split()
    while given and given[-1] in PARTICLES:
        sur.insert(0, given.pop())
    if not given and len(sur) > 1:
        given = [sur.pop(0)]
    return given, " ".join(sur)


def name_key(name):
    """Default person id: the folded name, 'name:robert-k-brayton'."""
    given, sur = name_parts(name)
    return "name:" + "-".join(given + sur.split())


def slug(text, n=40):
    return re.sub(r"-+", "-", re.sub(r"[^a-z0-9]+", "-", fold(text)))[:n].strip("-")


def kind_rules():
    """What this conference calls its kinds of papers: field "kinds" of data/atlas.yaml. Regular expressions
    (any case) that are looked for in the title of the session, or after "title:" in the title of the paper.

        kinds:
          industry: ["Designers' Forum", "^9.5 INDUSTRIAL"]
          demo: ["title: - a demo$"]
          paper: ["Industry 4.0"]                  # a plain paper, whatever the words of the session say
    """
    rules = load_yaml(DATA / "atlas.yaml", {}).get("kinds") or {}
    out = []
    for kind, words in rules.items():
        if kind not in WORK_KINDS:
            raise SystemExit(f"data/atlas.yaml: kinds: '{kind}' is not one of {', '.join(WORK_KINDS)}")
        for x in words:
            own = x.startswith("title:")
            out.append((kind, own, re.compile(x[6:].strip() if own else x, re.I)))
    return out


def work_kind(title, session, rules):
    """The kind of a line without "@": by data/atlas.yaml, then its own title, then the title of its session."""
    for kind, own, words in rules:
        if words.search(title if own else session):
            return kind
    for kind, words in TITLE_KIND:
        if words.search(title):
            return kind
    for kind, words in SESSION_KIND:
        if words.search(session):
            return kind
    return "paper"


def parse_program(path):
    """Read one programme file. Returns a list of items (dicts).

    Format, one item per line ("|" separates fields, ";" separates people):
        # comment
        @session Session title | Chair One; Chair Two     (chairs may be empty)
        Paper title | Author One; Author Two              (a paper of the workshop)
        @keynote Title | Speaker                          (also @invited, @talk, @panel)
        @poster Title | Authors                           (also @industry, @demo, @journal)
        @track industry Industry Track                    (the papers below are of this kind; the name of the
                                                           track is shown with each of them)
        @track                                            (back to the main part of the conference)
    A role in square brackets: "Qiang Xu [moderator]". A fuller name in braces
    when the printed one would be mixed up with another person: "C. Liu {C. L. Liu}".
    Papers and talks after a "@session" line belong to that session until the
    next "@session" line. A line without "@" is a paper, or what its track, its session or its
    own title says it is (work_kind).
    """
    items, session, track, rules = [], "", None, kind_rules()
    for no, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        kind = ""
        if line.startswith("@"):
            kind, _, line = line[1:].partition(" ")
        if kind == "track":
            what, _, name = line.strip().partition(" ")
            if what and (what not in WORK_KINDS or not name.strip()):
                raise ValueError(f"{path.name}:{no}: write '@track <{'|'.join(WORK_KINDS)}> <name of the track>'")
            track = (what, name.strip()) if what else None
            continue
        if kind and kind not in KINDS:
            raise ValueError(f"{path.name}:{no}: unknown kind '@{kind}'")
        if "|" not in line:
            raise ValueError(f"{path.name}:{no}: no '|' between title and people")
        title, _, people = line.partition("|")
        title = title.strip()
        names = [x.strip() for x in people.split(";") if x.strip()]
        authors = []
        for name in names:
            role, real = "", ""
            m = re.match(r"^(.*?)\s*\[([^\]]+)\]$", name)
            if m:
                name, role = m.group(1), m.group(2)
            m = re.match(r"^(.*?)\s*\{([^}]+)\}$", name)
            if m:
                name, real = m.group(1), m.group(2).strip()
            if kind == "session":
                role = role or "chair"
            authors.append({"name": name, **({"role": role} if role else {}), **({"as": real} if real else {})})
        if kind == "session":
            session = title
        in_track = track and kind in ("",) + WORK_KINDS
        if not kind:
            kind = track[0] if track else work_kind(title, session, rules)
        items.append({"kind": kind, "title": title, "authors": authors,
                      "session": "" if kind == "session" else session, "line": no,
                      **({"track": track[1]} if in_track else {})})
    return items


def write_json(path, obj, compact=False):
    path.parent.mkdir(parents=True, exist_ok=True)
    if compact:
        text = json.dumps(obj, ensure_ascii=False, separators=(",", ":"))
    else:
        text = json.dumps(obj, ensure_ascii=False, indent=1)
    path.write_text(text + "\n", encoding="utf-8")
