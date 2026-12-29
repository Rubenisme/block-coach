# Block Coach

A (locally runnable) website for an 8×8 block-placement puzzle block (https://apps.apple.com/us/app/block-puzzle/id1501811370).

- **Screenshot** → the recognized board and tray (editable), the best order and placement for the current tray, and a simulated chance of surviving the next 5 trays.
- **Screen recording** → every move reconstructed, up to 3 key moments ("you played X, Y was better"), with the video paused just before the move and both lines to step through. If the recording ends while a move is still possible, you also get advice for that final position.

## Setup

Use Linux with Python 3.11+ and a current stable [Rust toolchain](https://rustup.rs).
Installation builds the required simulation library. After changing Rust
sources, run `native/build.sh` again and restart any running app processes.

```bash
python3 -m venv .venv
.venv/bin/pip install -e '.[dev]'
```

PyAV's wheels bundle FFmpeg, so no system ffmpeg is needed.

## Run

```bash
.venv/bin/uvicorn blockcoach.web.app:app --host 0.0.0.0 --port 8000
```

On a phone, pick the actual size. On iOS, tap **Options → Actual Size** so Safari doesn't compress it.

Uploads and review results go to `var/`, which git ignores.

## Server deployment

The `deploy/` folder runs it on a small server behind Caddy:

- `blockcoach.service`: a systemd service on the server's own Python 3.12 (venv in `/opt/blockcoach`, data in `/var/lib/blockcoach`). It listens on `127.0.0.1:8090` only, runs as a throwaway sandboxed user, and stays out of the way: at most 2 simulations at once, low CPU and IO priority, and memory capped at 1 GB. Uploaded files are deleted once they are over 1 day old, at the next start or analysis; review results stay.
- `Caddyfile.snippet` and `authelia-rule.yml`: the site block (Authelia forward-auth, 300 MB uploads) and the access rule.
- `deploy.sh <ssh-host>`: packs the committed HEAD, copies it over SSH, installs it and restarts the service. The deployment machine compiles the Rust engine from HEAD. Use the same Linux architecture and a compatible libc as the server. The server needs neither GitHub access nor Rust.

```bash
./deploy/deploy.sh <ssh-host>
```

Settings (environment variables): `BLOCKCOACH_VAR` (data folder), `BLOCKCOACH_WORKERS` (Rust simulation threads per batch, default all cores), `BLOCKCOACH_KEEP_DAYS` (delete uploads after this many days; default never).

## Tests

```bash
.venv/bin/python -m pytest
```

Pytest builds the Rust library before collection. The tests cover:

- the rules (simultaneous row and column clears, bounding-box anchors);
- exhaustive search against brute force;
- exact recognition of both screenshots (and of the first video frame, see below);
- full reconstruction of a sample game with every step legal;
- the known mistake at 1:08.8;
- Rust results against the visible-tray search and seeded reference games;
- a no-hindsight check: cutting the recording after the decision gives the same finding.

The sample game is `data/raw/block-solver.bcpack` (2.7 MB): the still crops the browser filter would upload for a 15 MB, 78-second screen recording. The recording itself is not in git, so three tests that decode video are skipped. To run them, put the recording at `data/raw/block-solver.mp4`.

## How it works

| Part | File | Approach |
|---|---|---|
| Rules | `src/blockcoach/engine/board.py` | 64-bit bitboard. `apply_move` is the reference for placing and clearing. The anchor is the top-left of the piece's bounding box. |
| Tray search | `engine/search.py` | Every order and every placement of the visible pieces (numpy, de-duplicated). This is exact for "can the whole tray be placed". |
| Board value | `engine/heuristic.py` | Empty cells, isolated holes, filled/empty boundaries, and whether the hard shapes (3×3, 1×5, 2×3, big corners) still fit. |
| Survival | `engine/rollout.py`, `engine/dealer.py` | Monte Carlo over random future trays under the heuristic policy, using the same random futures when two boards are compared. Advice stops after 8 futures if every candidate survives all of them; otherwise it runs all 48. |
| Rust simulation | `native/src/lib.rs`, `engine/native.py` | Python deals each future once and supplies weights, points and shapes. Rust searches and plays the simulated trays. Work that several piece orders share is done once, with the same result (`cargo test` in `native/` checks this). Keep clearing, scoring and tie-breaking consistent with the visible-tray search. |
| Vision | `vision/grid.py`, `vision/cells.py` | Finds the 8×8 grid from its dark lines, then classifies cells by brightness and saturation. Tray pieces are measured at their fixed small scale. No neural network is needed for one fixed theme. |
| Filter | `web/static/filter.js`, `vision/pack.py` | Recordings are filtered in the browser before upload. Eight frames go to `/api/geometry` to find the board; then the video plays at 3× (or is stepped through by seeking if the device keeps skipping frames) and is sampled 20 times a second. The score, the board and each tray slot are watched separately, and an area is sent as a small JPEG crop once it has stood still for 3 samples, with the time span it stayed that way. Drag frames are never sent. The server averages the board crops to fit the grid lines exactly (the grid is slightly taller than wide), then rebuilds a 30 fps timeline of partial observations for the same reconstruction. The sample recording goes from 15 MB to 2.4 MB, the fast one from 73 MB to about 10 MB; the original stays on the phone and the review plays it from there. "Send the whole video instead" uploads the file as before. |
| Video | `vision/video.py`, `review/tracking.py` | PyAV decode at about 30 fps. The **tray** says which piece and in what order: after a refill each slot only reports "my piece is there" or "gone"; a piece that comes back was put back. You hold one piece at a time, so a pickup is placed for certain once another slot empties or a new tray (three pieces that stay) appears. The **board** says where: it is read in the latest stretch of agreeing frames before the next pickup, while nothing is held. The **score** decides between placements the board leaves open: the counter at rest must show the running total. A move the board can't settle yet is decided by the next one. When no tray can be followed, `review/reconstruct.py` falls back to chaining resting boards with legal moves. |
| Review | `review/attribute.py` | *Proven missed sequence*: before the move the whole tray could be placed; after it, no order works. *Estimated strategic improvement*: checked move by move. A move is blamed only if even its best follow-up ends worse: the 8 strongest tray endings before and after the move are simulated to pick the best line on each side, and the two are then compared on fresh futures. The line after the move must survive clearly shorter. Moves the footage can't put in one clear order are never blamed; the review adds a note instead. |
| Web | `web/app.py`, `web/static/` | FastAPI, SQLite and a single background worker. Plain HTML/JS, phone first. |

## NewWoodBlock rules

The web app uses a model of that game for advice and recording reviews
(`DEALER` in `review/run.py`). In code, pass `Dealer(new_wood_block=True)` to
`advise` or `find_mistakes`; without it they use the generic rules.

The model samples three distinct families uniformly from ten, then picks one of
each family's observed orientations uniformly (26 shapes in total). These are
estimates based on 1,127 recorded trays. Both visible search and Rust rollouts
still reward room for large corners, but no longer reserve space for 3×3
squares, five-cell lines or 2×3 rectangles. The setting does not filter detected
pieces or change points awarded for moves.

## Known limits and open checks

- **Survival figures are for a simple strategy.** Simulated games are played by the heuristic alone (best-looking board each tray). The live coach also ranks its top moves with simulation, and how its survival compares has not been measured (that needs a benchmark). Simulating the coach inside every simulation would be far too slow.
- **Simulator, not the real game.** The real game's piece odds are unknown. The generic dealer draws independently from a guessed catalogue (`engine/pieces.py`), so survival percentages are estimates. `Dealer.fit` can re-weight it from observed pieces once more recordings exist.
- **Scoring** is +1 per cell, 20 for one line and 50 for two lines in one move, measured from the on-screen score. Three or more lines at once haven't been seen yet (assumed +10 per extra line). Points are only a tie-breaker; survival is what the coach optimizes.
- **Score check:** the score display is read from every frame (`vision/score.py`, digit templates in `vision/digits.npz`). After a placement the counter waits up to a second, then counts the cells one by one, then the line points. Wherever it is at rest, the moves must add up to it; a move where they don't is marked uncertain and never blamed.
- **Video corrections:** screenshots can be corrected in the UI, recordings cannot yet. Unresolved steps are listed, but the observations can't be edited. When the end of a recording can't be read, the last readable position is shown with its time in the screenshot editor, and advice is only given after you confirm it.

## Contributing

Issues and pull requests are welcome. Run the tests before sending a change (see [Tests](#tests)). Contributions are accepted under the same license as the project.

## License

Block Coach is by [Rubenisme](https://github.com/Rubenisme) and is licensed under the [GNU Affero General Public License v3.0 or later](LICENSE). In short:

- You may use, change and share it, also commercially.
- If you share a changed version, or run one as a website others can use, you must offer its full source code under the same license.
- The page footer credits the author and links to the source. Under the additional terms in [NOTICE](NOTICE), copies and changed versions must keep that credit visible.

Please don't publish a copy under the name "Block Coach" as if it were the original; give your version its own name.

The screenshots and the sample game in `data/raw/` show the game's own artwork. They are only for the tests and are not covered by the license.

