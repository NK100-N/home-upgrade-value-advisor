# Browser demo

`index.html` is a self-contained page: download it and open it in any browser,
with no server or install. Enter a house (or start from an example), and the
page ranks all 14 upgrades by their estimated association with sale value, each
with a 90% range and a reading: higher value, unclear (range includes $0), or
unstable.

It runs the promoted model, gradient boosting with 600 trees plus its 20
bootstrap refits, in JavaScript (`web/advisor_engine.js`). The model is
exported from the bundle built on 2006–2009 development sales.
`scripts/verify_web_demo.py` checks that the page gives the same dollars as the
Python advisor (`$0` difference on 354 house-upgrade pairs).

The page contains only fitted parameters and aggregate statistics. Unlike the
full service, it does not list comparable sales, because that would republish
individual sale records.

Rebuild after promoting a new bundle:

```bash
uv run dsm-project --config configs/ames.toml promote
uv run python scripts/build_web_demo.py --bundle artifacts/advisor
uv run --with mini-racer python scripts/verify_web_demo.py
```
