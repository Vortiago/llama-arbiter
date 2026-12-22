# bin/web — the router dashboard

The dashboard is a static site with no build step and no runtime dependency.
`bin/router/web/handler.py` serves it under `/router/`.

It starts in three steps:

1. `index.html` loads `shell.js`. The router answers each view's address, such
   as `/router/caches`, with this same page.
2. `shell.js` mounts the view that the address names. It takes the view from
   `views/registry.js`.
3. `lib/feed.js` opens one stream, `/router/live`. The router sends each part of
   its status when that part changes. A view names the parts it reads.

The page needs a router that serves `/router/live`. After an update, restart the
router: it reads these files on each request, but not its own code.

## Where things are

- `views/<name>/`: one folder for each view, with its page, its styles, its
  logic and its tests. In a view, a file with a test beside it uses no DOM.
- `components/<name>/`: parts that more than one view uses.
- `lib/`: the stream, the status, units, model addresses, and the toolkit's files.
- `fonts/`: Chakra Petch 600 for headings and numbers, under the Open Font
  License (`fonts/OFL.txt`).

## Checks

Run the gate before you commit:

    npm install               # once, for the type gate
    node tools/check.mjs

## Text on the page

Labels and values only. A heading is one or two words. No sentence explains a
panel or tells what a number already shows.

## Vendored files

These files are unchanged copies from the vanilla-web toolkit:

- `lib/templates.js`
- `lib/format.js`
- every file in `tools/`

Extend these files. Do not fork them. Some of their exports are never called
here. Those exports are library surface. They are not dead code.

These files also name `SKILL.md`, `docs/adr/*`, and issue numbers such as
`(#42)`. Those names belong to the toolkit. This repository has no file and no
issue that matches them.

## Changed copies

These copies are changed on purpose. A later copy from the toolkit must not undo
a change.

- `lib/render.js`: `reconcileList` keeps a queue of nodes per key. With one node
  per key, two items with the same key add nodes on every pass.
- `lib/chrome.js`: `wireErrorBar` does not send errors to `/api/client-errors`.
  No route here serves that path. The router forwards an unrouted path to a
  backend, instead of answering 404.
- `shell.js`: it also starts the header's state line (`lib/header.js`) and reads
  the usual swap times (`lib/usual.js`). It sets the page's title at the first
  view too. The toolkit's issue numbers are removed.
