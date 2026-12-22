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
- `items[].kind` is `paper`, `poster`, `keynote`, `invited`, `talk`, `panel` or `session`
  (a session lists its chairs, role `chair`). Only papers and posters make co-author links.
  A poster is a work shown in a poster session (also: interactive presentations, late breaking
  results, a PhD forum); it is counted apart from the papers. A programme line `@poster Title | Authors`
  is a poster, and so is any paper in a session whose title says so (`POSTER_SESSION` in `tools/atlas_lib.py`).
- `editions[].host` (only when set): the short id of another conference atlas that this edition was held
  together with (same week, usually the same city), e.g. a Reed-Muller Workshop held with ISMVL:
  `"host": "ismvl"`. In `data/workshops.yaml` it is the field `host`. The combined atlas draws a
  workshop held inside a conference partly inside that conference's galaxy (fully inside when every
  edition was held there; half inside when half of them were). An event that belongs to two conferences held
  together names both, separated by a space, e.g. the Work in Progress session of DSD and SEAA:
  `"host": "dsd seaa"`; in the combined atlas the two host galaxies touch, and the event's galaxy lies
  where they touch, half in each.
- `people[].dblp` (dblp person ids) and `people[].orcid` are filled when known.
  They are the safest way to say that two people of two conferences are one person.

## How the combined atlas joins people of different conferences

A separate repository (the *combined atlas*) reads the `exchange.json` of every conference
atlas and builds one web page with the same viewer. Two people of two conferences become
one person when:

1. they have the same ORCID or the same dblp id; or
2. their names fold to the same key, or a short spelling fits exactly one full name
   (the same rule as inside one atlas: "B. Steinbach" = "Bernd Steinbach"); or
3. the combined atlas's own `people.yaml` says `same` (with evidence); it can also say
   `different` to keep namesakes apart.

The viewer then shows, for every person, the conferences they took part in, and can colour
the circles by conference.
