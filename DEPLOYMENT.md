# Deploy FedShield-IoT on Render

Deploy React and FastAPI together as **one Docker web service**. The included Dockerfile builds React and serves it through FastAPI. No separate Vercel frontend, API URL, or CORS configuration is needed.

## 1. Deploy the dashboard

1. Sign in at https://dashboard.render.com/ and select **New > Web Service**.
2. Connect GitHub and select `AlapatiAbhinavChowdhary/FedShield-IoT`.
3. Select branch `main`, language/runtime **Docker**, and Dockerfile path `./Dockerfile`. Leave Root Directory empty.
4. Leave the Docker Command override empty: the image includes its startup command.
5. Set the health check path to `/api/health`.
6. For real CPU inference, start with at least **2 GB RAM** (an estimate, not a measured cloud minimum). Use one worker, as configured. Smaller instances can run out of memory with PyTorch and larger uploads. Review the current plan price before selecting it.
7. Click **Deploy Web Service**. Wait for the build and startup to finish, then open the `onrender.com` URL shown by Render.

Without model artifacts the dashboard works in clearly labeled demo mode; CSV inference and genuine replay remain disabled. GitHub Pages or a static-only deployment cannot run this PyTorch backend.

## 2. Enable the trained models

The public Git repository deliberately excludes weights, preprocessing artifacts, the full dataset, and your downloaded Drive ZIP. The following bundle must be supplied separately.

On your computer, from the project folder, run:

```powershell
.venv\Scripts\python scripts/package_models.py
```

This creates `FedShield-IoT-models.zip` and `FedShield-IoT-models.sha256.txt` beside the repository. The ZIP contains the five selected checkpoints, corrected fitted preprocessor, metadata, 500 replay records, a sample CSV, and verification data. It does not contain the full dataset.

1. Upload this small ZIP to storage you control that provides a **direct HTTPS download URL** (for example, a signed object-storage URL). A Google Drive preview/share-page URL is not a direct ZIP download URL. Only use your own trusted bundle: the joblib artifact is executable Python serialization.
2. In Render > your service > **Environment**, add:

   | Variable | Value |
   |---|---|
   | `ARTIFACTS_URL` | Direct HTTPS URL to that ZIP; keep signed URLs in Render settings, not GitHub |
   | `ARTIFACTS_SHA256` | The 64-character value in `FedShield-IoT-models.sha256.txt` |

3. Save and redeploy. The startup script downloads the ZIP, checks its SHA-256, allows only known artifact filenames, and installs it before starting FastAPI. A bad download/hash stops startup rather than serving unverified models.
4. Open the website and click **Refresh artifacts**. All five configurations should show **Inference ready**.
5. In **Traffic monitor**, choose **Dataset replay**, then **Start replay**.
6. In **CSV analysis**, upload your local `artifacts/example_upload.csv` and run inference.
7. Verify `/api/models` reports `ready: true` for A–E and `replay_available: true`. `/api/health` alone checks the server, not model readiness.

The URL must remain valid whenever the service restarts or redeploys, because startup downloads the bundle each time. Update expiring signed URLs before presenting. For durable storage, a paid Render service can instead mount a persistent disk at `/var/data`, put the extracted files in `/var/data/artifacts`, set `FEDSHIELD_ARTIFACTS=/var/data/artifacts`, and leave `ARTIFACTS_URL` unset. Files outside a persistent disk are ephemeral.

## 3. Presentation checklist

- Test the hosted CSV and replay features after deployment; local validation does not prove cloud validation.
- Keep http://127.0.0.1:8010 available as an offline fallback.
- Label replay as recorded dataset traffic with real inference, not live network monitoring.
- This is a research demo, without user accounts or production abuse protection. Use an access-controlled hosting setup for private traffic data and restrict presentation access as appropriate.

## Local container check (optional)

With Docker Desktop running, from the repository:

```powershell
docker build -t fedshield-iot .
docker run --rm -p 8011:10000 --mount "type=bind,source=$($PWD.Path)\artifacts,target=/app/artifacts,readonly" fedshield-iot
```

Open http://localhost:8011. Stop with Ctrl+C. The bind mount keeps model files outside the image.

## Troubleshooting

- **Artifacts missing:** configure the download variables or the persistent-disk path.
- **Model download failed:** check the direct URL's expiry, access, ZIP structure, and SHA-256. Regenerate the bundle using `package_models.py` if needed.
- **Preprocessor version mismatch:** the installed original pipeline requires `scikit-learn==1.6.1`; retain that pin.
- **Memory limit / process killed:** increase the instance RAM or reduce CSV batch size. Do not add workers without accounting for duplicated model memory.
- **Slow first request:** importing PyTorch and validating five checkpoints takes time; warm `/api/models` before presenting.

Official references checked December 1, 2026: [Docker deployments](https://render.com/docs/docker), [web services and ports](https://render.com/docs/web-services), [free-service limitations](https://render.com/docs/free), [persistent disks](https://render.com/docs/disks).
