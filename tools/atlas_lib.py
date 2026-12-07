"""Shared helpers for a conference authors atlas (the same file in every atlas).

Words used here:
- *programme file*: one text file per workshop in data/programs/, copied by
  hand from the programme page of that workshop (see data/programs/README.md).
- *item*: one line of a programme: a paper, a poster, a keynote, an invited talk,
  another talk, a panel, or a session with its chair(s).
- *person*: one real human. Workshop papers are often not in dblp, so a
  person is found by the name. The build joins spellings of one name ("R. Brayton",
  "Robert K. Brayton") and the file data/people.yaml holds our own checked
  decisions on top of that.
"""
import json
import pathlib
import re
import unicodedata

import yaml

ROOT = pathlib.Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
PROGRAMS = DATA / "programs"
CONFIDENCE = ("high", "medium", "low")
# Kinds of items. "paper" is a paper of the workshop. "poster" is a work shown as a poster
# (a poster session, interactive presentations, late breaking results, a PhD forum): like a
# paper it is joint work and joins its authors with lines, but it is counted apart.
# The talks are items of the programme that are not papers: they count separately and never
# change the paper numbers. "session" is not a talk: it only records who chaired it.
WORK_KINDS = ("paper", "poster")
TALK_KINDS = ("keynote", "invited", "talk", "panel")
ROLE_KINDS = ("session",)
KINDS = WORK_KINDS + TALK_KINDS + ROLE_KINDS
# A paper in a session with one of these words in its title is a poster
# ("Poster Session 2", "IP3 Interactive Presentations", "Late Breaking Results", "PhD Forum").
POSTER_SESSION = re.compile(r"poster|interactive presentation|late[- ]breaking|\bph\.?\s?d\.?\s?forum|\bphdf\b", re.I)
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


def parse_program(path):
    """Read one programme file. Returns a list of items (dicts).

    Format, one item per line ("|" separates fields, ";" separates people):
        # comment
        @session Session title | Chair One; Chair Two     (chairs may be empty)
        Paper title | Author One; Author Two              (a paper of the workshop)
        @keynote Title | Speaker                          (also @poster, @invited, @talk, @panel)
    A role in square brackets: "Qiang Xu [moderator]". A fuller name in braces
    when the printed one would be mixed up with another person: "C. Liu {C. L. Liu}".
    Papers and talks after a "@session" line belong to that session until the
    next "@session" line. A paper in a poster session (see POSTER_SESSION) is a poster.
    """
    items, session = [], ""
    for no, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        kind = "paper"
        if line.startswith("@"):
            kind, _, line = line[1:].partition(" ")
        if kind not in KINDS:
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
        elif kind == "paper" and POSTER_SESSION.search(session):
            kind = "poster"
        items.append({"kind": kind, "title": title, "authors": authors,
                      "session": "" if kind == "session" else session, "line": no})
    return items


def write_json(path, obj, compact=False):
    path.parent.mkdir(parents=True, exist_ok=True)
    if compact:
        text = json.dumps(obj, ensure_ascii=False, separators=(",", ":"))
    else:
        text = json.dumps(obj, ensure_ascii=False, indent=1)
    path.write_text(text + "\n", encoding="utf-8")
