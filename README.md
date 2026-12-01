# FedShield-IoT

React research dashboard and FastAPI/PyTorch inference backend built from `Research2.ipynb` at repository commit `f40983f417a8a83013e900ca1de4a58ef3bbd2de`.

## Presentation quick start (Windows)

Install Python 3.12 and Node.js 20.19+ or 22+. In this folder:

```powershell
powershell -ExecutionPolicy Bypass -File .\start.ps1
```

Open **http://127.0.0.1:8010**. The script installs dependencies, builds React, and serves the full application from FastAPI. No cloud account or trained artifacts are needed for the clearly labeled synthetic demo and saved research analytics. Internet is needed for the initial dependency installation. After setup, launch offline with:

```powershell
.venv\Scripts\python -m uvicorn backend.app:app --host 127.0.0.1 --port 8010
```

The font has a system fallback when offline. Stop with Ctrl+C. Do not expose this unauthenticated local research server publicly.

## Manual setup / development

```sh
python3.12 -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
npm ci
npm run build
python -m uvicorn backend.app:app --host 127.0.0.1 --port 8010
```

For frontend development, run `npm run dev` in another terminal. Vite forwards `/api` to port 8010. FastAPI API documentation: http://127.0.0.1:8010/docs.

## What is real, simulated, or unavailable?

| Feature | Meaning |
|---|---|
| Research metrics | Actual saved final test output, notebook cell 90 (zero-based). No fresh evaluation is claimed. |
| Confusion matrices | Five original embedded PNG outputs, cell 92; not reconstructed or approximated. |
| Synthetic demo | Scripted illustrative categories only. No inference, probability, dataset provenance or live capture claim. |
| Dataset replay | Authentic held-out rows exported from Drive, with genuine checkpoint inference when artifacts are installed. Not live network traffic. |
| CSV analysis | Real PyTorch inference only; disabled without validated artifacts. Uploaded CSVs are not saved. |
| Federated topology | Conceptual visualization of the five simulated training clients. No federated training runs in the website. |
| Model switching | Switches metrics and matrices immediately; inference loads that experiment's checkpoint, never substitutes another model. |

The research comparison is side-by-side saved evidence for B and E, not a claim that they have been run on the user's upload. Replay uses a balanced presentation subset and must not be used to reproduce full-test metrics.

## Install original Drive artifacts

1. Open your existing Colab notebook with access to the original Google Drive.
2. Copy the entire contents of `scripts/export_from_colab.py` into a new Colab cell and run it. It mounts Drive, copies the exact saved checkpoints and fitted pipeline, exports raw held-out rows, records package versions and SHA-256 checksums, and downloads `fedshield_artifacts.zip`. It does not retrain or refit.
3. Extract the ZIP contents directly into this repository's `artifacts/` folder (no extra nested folder).
4. Compare `export_versions.json` with your local environment. For joblib compatibility, use the same scikit-learn, numpy, pandas and joblib versions as the original export environment; consult the environment used when the pipeline was originally saved if Colab has since changed. Do not ignore scikit-learn version warnings or refit the pipeline on uploads.
5. Restart FastAPI, click **Refresh artifacts**, and select the configuration. Load `example_upload.csv` in CSV analysis. Choose Dataset replay in Traffic monitor.

Then run `python scripts/verify_artifacts.py`. It checks the export's file checksums and compares 20 local predictions per model against the notebook's saved test predictions when those prediction files are available. A mismatch must be investigated before claiming notebook-equivalent inference. The checksum manifest detects accidental changes; it is not a cryptographic signature from a third party.

Required source files in `/content/drive/MyDrive/FL_IoT_Research/`:

| Destination filename under artifacts/ | Original Drive path relative to FL_IoT_Research/ |
|---|---|
| metadata.json | metadata.json |
| corrected_preprocessor.joblib | research_split/corrected_preprocessor.joblib |
| A_FedAvg_round_2.pth | research_split/corrected_experiments/A_FedAvg_round_2.pth |
| B_FedProx_round_3.pth | research_split/corrected_experiments/B_FedProx_round_3.pth |
| C_FedAvg_Weighted_round_3.pth | research_split/corrected_experiments/C_FedAvg_Weighted_round_3.pth |
| D_FedProx_Weighted_round_3.pth | research_split/corrected_experiments/D_FedProx_Weighted_round_3.pth |
| E_FedAvg_MinoritySampling_round_3.pth | research_split/minority_experiment/E_FedAvg_MinoritySampling_round_3.pth |
| replay.csv | Generated from X_test.pkl and y_test.npy by the export script |

Each model can be installed independently with the common pipeline and metadata. Only load trusted artifacts you created: joblib deserialization can execute Python. Artifacts are local administrator files, never accepted through the upload API. Set `FEDSHIELD_ARTIFACTS` to use another folder. Restart after replacing artifacts because validated models are cached.

## Exact model and preprocessing

`backend/model.py` is extracted verbatim from cell 83: 36 scalar features tokenized by learned feature weights/biases, a learned CLS token, dimension 128, 8 heads, 6 TransformerEncoder layers, feed-forward dimension 512, GELU, dropout 0.1, LayerNorm/ReLU/Dropout/Linear classification head, 1,199,877 parameters. Strict state-dict loading and evaluation mode are used on CPU, with inference batches of 128. Class order: DDoS, DoS, Normal, Reconnaissance, Theft.

The corrected fitted ColumnTransformer (cell 69) applies median imputation and StandardScaler to 33 numerical columns, followed by most-frequent imputation and OrdinalEncoder (unknown=-1) to `flgs`, `proto`, `state`. It was fitted on permitted training rows only. **The exact numerical column names/order come from the exported metadata and fitted transformer, not guesses.** The API selects the 36 raw columns in metadata order; target and identifier columns are ignored. It does not fit or scale again. Missing columns, duplicate headers, invalid numeric values and infinities are rejected; missing values are handled by the fitted imputers.

Do not use the earlier `preprocessor.joblib`, smoke-test checkpoints, or uncorrected experiment files. The selected final checkpoints are the validation-selected ones listed above.

## Evidence and limitations

`python scripts/extract_research.py` reproduces `public/research/results.json`, original matrix PNGs, and the model definition without executing training cells. The JSON records notebook SHA-256 and source commit.

FedProx has 99.0619% accuracy and 0.7232 macro-F1. Minority-aware FedAvg has 98.5436% accuracy, 97.43% Normal recall and 3.47% Theft recall (11/317). Theft classification remains poor. E's improved category recall does not establish better binary malicious-traffic detection. Experiments use simulated clients, three rounds, limited training subsets and a single seed. This application is a local research demonstrator, not a production IDS or network sensor.

## Tests

```sh
python -m pytest -q
npm run build
```

Tests cover missing-artifact refusal, CSV limits and malformed input, exact original matrix preservation, known research metrics, and end-to-end CPU inference against direct PyTorch output using **temporary random-weight test fixtures only**. Test weights are never shipped or used by the dashboard. Real trained-checkpoint validation requires your Drive export.

## Suggested three-minute presentation

1. Overview: explain the five simulated clients and one FT-Transformer architecture.
2. Research analytics: compare B and E; explain the trade-off between accuracy and minority-class recall. Show the original E matrix and acknowledge 306 missed Theft classifications.
3. Traffic monitor: start Synthetic demo and explicitly say it demonstrates the interface, not actual inference. If artifacts are installed, choose Dataset replay and explain that predictions are genuine but traffic is recorded.
4. CSV analysis: show artifact readiness and classify `example_upload.csv` when installed. Otherwise explain exactly which trained artifacts are needed; do not claim detection is running.

## Packaging / hosting

See [DEPLOYMENT.md](DEPLOYMENT.md) for step-by-step Render deployment using the included Dockerfile. React and FastAPI run together on one URL. Model artifacts are supplied separately through a verified ZIP or mounted storage; they are not committed to GitHub.

`npm run build` creates `dist/`. FastAPI serves it on the same origin. A static host can serve the demo and saved evidence, but cannot run this PyTorch backend.

## Verified comparison with the reference project

The reference project's [round-5 global confusion matrix](https://github.com/Suliman101-dev/Federated-Learning-Based-IDS-for-IoT/blob/197068a8fb3db64c5a470d299da5d5b86d36570f/figures/server_cm_last_round.png) reports 61/317 correct Theft classifications (19.24%) and 1,586/1,909 correct Normal classifications (83.08%). Our Experiment E achieves 11/317 (3.47%) and 1,860/1,909 (97.43%), respectively. We do **not** outperform the reference on reported Theft recall. Our demonstrated Theft improvement is relative to our own A-D baselines (0/317). Different training and preprocessing setups mean this is not a controlled head-to-head comparison.
