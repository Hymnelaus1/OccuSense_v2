# Demo-day checklist (Week 15, 5–10 minutes)

Bring your own laptop with the project fully set up.

## Before the session

- [ ] `python -m venv .venv` and `pip install -r requirements.txt` finished without errors
- [ ] `python run_all.py` finished (about 10 minutes) so that `models/saved_models/occupancy_model.joblib` exists
- [ ] `python -m pytest -q tests` passes
- [ ] `python demo/demo.py --no-show` runs and writes `demo/demo_output.png`
- [ ] Backup: `demo/samples/` has three ready-made days (22 Dec, 23 Dec, 10 Jan); the slides contain the result figures in case the laptop fails

## Order of the demo

1. **Load and preprocess:** `python demo/demo.py --day 23dec` (prints the 4 steps: load → preprocess → predict → result)
2. **Run the trained model on new examples:** `python demo/demo.py --day 23dec --stream` (readings one by one)
3. **Visualise:** the saved picture shows true vs. predicted count, light and CO2
4. **Key point – the failure:** `python demo/demo.py --day 10jan` (three people with little light, predicted empty) and why the two-stage model fixes presence but not the count

Each sample day is predicted by a model that was not trained on that day.

## Questions to be ready for

See `presentations/QA_and_demo_notes.docx`.
