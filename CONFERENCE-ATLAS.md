# Conference atlases: one format for all

Each conference has its own atlas in its own public repository
(for example [IWLS](https://github.com/ATLAS-science/IWLS_ATLAS) and
[IWSBP](https://github.com/ATLAS-science/IWSBP_Atlas)).
All of them use **the same tools and the same web page**; only the data differ.
This file describes what is shared, so that a combined atlas can follow one person
across all conferences.

## What is the same in every atlas

| File | Same everywhere? |
|---|---|
| `tools/atlas_lib.py`, `tools/build_atlas.py`, `tools/check_atlas.py` | yes, copied as they are |
| `docs/index.html` | yes (the build writes only the title into it) |
| `data/programs/README.md` | the format part is the same |
| `data/atlas.yaml` | no: the name, links and texts of this conference |
| `data/workshops.yaml`, `data/programs/*.txt`, `data/people.yaml` | no: the data |

To start an atlas for a new conference: copy the tools and `docs/index.html`, write
`data/atlas.yaml`, `data/workshops.yaml` and one programme file per year, then run
`python3 tools/check_atlas.py && python3 tools/build_atlas.py --layout`.

A workshop that is **always** held inside one conference gets no repository of its own: it lives in a folder
of that conference's repository, for example `ulsi/` in the ISMVL atlas, with its data in `ulsi/data/` (the same
files as above) and its page in `docs/ulsi/` (a copy of `docs/index.html`). The same tools build it when
the environment variable `ATLAS_SUB` names the folder: `ATLAS_SUB=ulsi python3 tools/build_atlas.py`.
Its exchange file is then `docs/ulsi/exchange.json`.

## The exchange file: `docs/exchange.json`

Every build writes it. It is served by GitHub Pages at `<site>/exchange.json`, so any other
page or program can read it. Version 1:

```json
{
  "format": "conference-atlas-exchange",
  "version": 1,
  "conference": {"id": "iwsbp", "short": "IWSBP", "name": "International Workshop on Boolean Problems",
                 "edition_word": "workshop", "repo": "https://github.com/...", "site": "https://...github.io/.../"},
  "editions": [{"n": 13, "year": 2018, "dates": "September 19-21, 2018", "place": "Bremen, Germany",
                "web": "https://...", "programme": true}],
  "people": [{"id": "name:bernd-steinbach", "name": "Bernd Steinbach", "aliases": ["B. Steinbach"],
              "dblp": [], "orcid": "", "affiliations": [], "confidence": "high", "why": "..."}],
  "items": [{"id": "iwsbp2018:001", "edition": 13, "year": 2018, "kind": "paper",
             "title": "Derivative Operations for Classes CN of Boolean Functions", "session": "Session 1",
             "people": [{"id": "name:bernd-steinbach", "as_printed": "Bernd Steinbach"}]}]
}
```

- `people[].id` is the person inside **this** conference: `name:` + the folded name
  (no accents, lower case, words joined by `-`).
- `items[].kind` says what the item is. The first group is joint work: it makes co-author links, and every
  kind is counted apart, each work in one kind only.

  | kind | what it is |
  |---|---|
  | `paper` | a research paper of the conference |
  | `industry` | a paper of the industry part of the conference (Industry Track, Industrial Session) |
  | `demo` | a demonstration (System Demonstrations, Demo Night, "Live demonstration: ...") |
  | `poster` | a poster (poster session, interactive presentations, late breaking results, PhD forum) |
  | `journal` | a paper of a journal that was presented at the conference (a journal track): it is counted here only, never also as a paper |
  | `keynote`, `invited`, `talk`, `panel` | items of the programme that are not papers; no co-author links |
  | `session` | a session; its people are the chairs (role `chair`) |

- `items[].track` (only when set): the name the conference itself gives to that part, e.g. `"Industry Track"`.
  The page shows it next to the kind: "industry paper · Industry Track, ACL 2026".

How a line of a programme file (`data/programs/*.txt`) gets its kind (`tools/atlas_lib.py`), the first that fits:

1. a line `@industry Title | Authors` (or `@demo`, `@poster`, `@journal`, `@keynote`...) says it itself;
2. the lines after `@track industry Industry Track` are of that kind and carry the name of the track, until the
   next `@track` line (`@track` alone goes back to the main part of the conference);
3. the field `kinds` of `data/atlas.yaml` lists what this conference calls its sessions, e.g.
   `industry: ["Designers' Forum"]`;
4. clear wordings in the title of the paper or of the session ("Live demonstration: ...", "Poster Session 2",
   "Industry Track", "Journal track");
5. everything else is a `paper`.

The page has one list, "Show", with a tick box for every kind the atlas has. The map, the lists and the numbers
follow it.

- `editions[].host` (only when set): the short id of another conference atlas that this edition was held
  together with (same week, usually the same city), e.g. a Reed-Muller Workshop held with ISMVL:
  `"host": "ismvl"`. In `data/workshops.yaml` it is the field `host`. The combined atlas draws a
  workshop held inside a conference partly inside that conference's galaxy (fully inside when every
  edition was held there; half inside when half of them were). An event that belongs to two conferences held
  together names both, separated by a space, e.g. the Work in Progress session of DSD and SEAA:
  `"host": "dsd seaa"`; the combined atlas puts its galaxy between the two galaxies.
- `people[].dblp` (dblp person ids) and `people[].orcid` are filled when known.
  They are the safest way to say that two people of two conferences are one person.

## How the combined atlas joins people of different conferences

A separate repository (the *combined atlas*) reads the `exchange.json` of every conference
atlas and builds one web page with the same viewer. Two people of two conferences become
one person when:

1. they have the same ORCID or the same dblp id; or
2. their names fold to the same key, or a short spelling fits exactly one full name
   (the same rule as inside one atlas: "B. Steinbach" = "Bernd Steinbach"); a name or a short
   spelling that fits several people of dblp needs a shared co-author too; or
3. the combined atlas's own `people.yaml` says `same` (with evidence); it can also say
   `different` to keep namesakes apart; or
4. the combined atlas's `same-people.json` lists them: people found by the same ORCID, by shared
   co-authors or by several signs weighed together (see the README). Pairs that are not clear stay two circles, and the
   search box shows them in one frame, "Possibly the same person".

The viewer then shows, for every person, the conferences they took part in, and can colour
the circles by conference.
