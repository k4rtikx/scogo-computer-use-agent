# Example tasks

> Legacy task examples. Virtual actions change simulated state only. Real desktop policies use heuristics and can miss risky operations. Read the [safety guide](../docs/SAFETY.md) first.

## Virtual demo desktop (`python -m openskydive demo`)

The scripted demo planner recognizes the following patterns. For multilingual examples, copy the original task text from the linked fixtures.

| Task | What happens |
| --- | --- |
| `Write a note: Skydive streams live screen video` | Opens Notes, types the text after the colon, done. |
| `Take a note: Buy milk` / `Save this in Notes: …` | Same as above with alternate phrasing. |
| [Chinese Notes command](../openskydive/bench.py#L37) (`notes-zh`) | Opens Notes and types the requested UTF-8 text. |
| `Send a message: Launch checklist is ready` | Opens Messages, focuses the input, types, then triggers the **approval modal** on Send. |
| [Chinese message task](../training/data/virtual/eval.jsonl#L26) (`t027`) | Drafts a message for the Skydive Team and requests approval. |
| `Delete roadmap.md` | Opens Files, selects the row, then triggers the **approval modal** on Delete. |
| `Delete nonexistent.txt` | Reports that the file was not found. |
| `Annotate the photo` / `Circle the sun in the photo` | Opens Photos and draws a labelled circle around the sun. |

Approving sends the simulated message or deletes the virtual file. Denying stops
the task and reports that the action was skipped. You can type mid-task
guidance in the Activity composer at any time.

## Real desktop (`python -m openskydive serve`)

Try these examples with a vision model. Results depend on the model.

- “Summarize what's on my screen.”
- “Open the Start menu and search for Notepad.”
- “Write a TODO list in the open notes app.”
- “Point to the settings button and explain what it does.”
- “Read the text in the current dialog and tell me what it asks.”
- “Remember that I always prefer dark mode.” (stores a memory when a task is active)

The default **balanced** policy uses heuristics. The following are expected outcomes.

- Typing/opening/viewing → allowed.
- Clicking Send / Delete / Pay, installing, system changes, or acting in
  password managers/terminals/system settings → approval modal.
- Typing `rm -rf /`, `format c:`, disk formatting or shutdown commands → blocked.
