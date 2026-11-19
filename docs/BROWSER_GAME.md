# Browser mahjong: usable UI, not a training benchmark

A local four-player red-five riichi mahjong game was built with **one human vs three Mortal V4 bots**, supporting East-game and hanchan play, common calls and wins, UI controls, and replay export/import.

- Uses RiichiEnv 0.4.10 as game engine.
- Enforces legal actions through engine-generated choices.
- Preserves information separation: hidden opponent hands and wall are not sent to an active game client. Reveal is limited to legally visible states or post-game.
- In-browser replay history and JSON import/export, with validation/size caps.
- Live game state is process memory: a server restart does **not** resume an in-progress game.
- The opponent is an **external public Mortal checkpoint**, not the project's trained 202M student or newly improved policy.

## Source snapshot

`browser_game/server.py`, `engine_adapter.py`, frontend JavaScript/CSS/HTML/SVG and tests are included. Some image assets of uncertain redistribution provenance are omitted. The distributed SVG tile shapes and glyph outlines have an OFL attribution note in `browser_game/static/tiles-LICENSE-NOTE.txt`. **No font files are distributed.**

The runnable game requires compatible local third-party Mortal assets and a RiichiEnv Python environment, which are **not** bundled. The sample source is for code review, not a hosted public multiplayer service.

## What this demonstrates

- A real user-facing interface with CPU opponent inference.
- Engine-backed state separation.
- Several hand/turn transitions and resumable browser-side replay viewing.
- Meaningful adapter and HTTP tests.

It does **not** show that experimental training improved a policy's strength. It also does not prove every possible rare mahjong rule event is exhaustively tested.
