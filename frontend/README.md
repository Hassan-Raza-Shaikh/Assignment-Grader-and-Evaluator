# Classify marking app: front end

React + TypeScript + Tailwind, built with Vite (DECISIONS D10). It talks only to the local server in
`src/gradeai/api/`; nothing is loaded from the internet (system fonts, no CDNs).

You do not need Node to *use* the app: the built files are committed in `src/gradeai/api/static/` and
`python scripts/serve.py` serves them. You need Node only to change the front end.

```bash
npm install
npm run dev     # http://localhost:5173, forwards /api to the server on :8600 (start that first)
npm run build   # type-checks, then writes the build into src/gradeai/api/static/ (commit it)
```

## Where things are

| Path | What it is |
|---|---|
| `src/api.ts` | Every server call. Adds the `X-Classify` header the server requires for changes. |
| `src/types.ts` | Shapes of the server's JSON (mirror of `src/gradeai/api/app.py`). |
| `src/state.tsx` | App-wide state: server status, the new-batch draft (kept in localStorage), reviewer name. |
| `src/pages/` | One file per screen: batches, new batch (3 steps in `new/`), job progress, review, rubrics. |
| `src/components/review/` | Pieces of the review screen: student list, page viewer, marks panel, overview, flags, history. |
| `src/components/ui.tsx` | Small hand-written building blocks (buttons, cards, dialogs, toasts). |

The rubric checks in `components/RubricEditor.tsx` mirror `gradeai.marking.rubric.rubric_problems`; the
server checks again before approving, so the browser is never the only guard.
