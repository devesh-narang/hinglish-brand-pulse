# Deploying the demo to Hugging Face Spaces

The free CPU Space (2 vCPU, 16 GB RAM) is enough. Hosting costs nothing.

## 1. Build the Space folder

```powershell
python scripts/build_space.py
```

This creates `build/space/` with the app, the package, the small TF-IDF models (about 8 MB), the synthetic demo data, the result files, a `Dockerfile` and a Space `README.md` with the required header (`sdk: docker`, `app_port: 7860`).

To ship the fine-tuned transformers too, add `--with-transformers`. That adds about 3.3 GB, and the app then loads in about 30-60 s on the free tier instead of about 5 s. The TF-IDF version is the better first deploy.

## 2. Create the Space and push

1. On https://huggingface.co/new-space, pick a name, choose **Docker** → **Blank**, hardware **CPU basic (free)**, visibility **Public**.
2. Create a **write** access token at https://huggingface.co/settings/tokens. Keep it out of the repo.
3. Push the folder:

```powershell
pip install -U huggingface_hub
```

```powershell
hf auth login
```

```powershell
hf upload <your-username>/hinglish-brand-pulse build/space . --repo-type space
```

The Space builds the Docker image (about 4-6 minutes the first time) and then shows the app.

## 3. Check it

- The dashboard opens with the "Simulated demo data" banner.
- The "Try a comment" tab answers within a second.
- The "Model results" tab shows the results tables.

## Notes

- **Never upload real scraped YouTube comments.** The app only shows `data/processed/scored_youtube.parquet` when it exists locally, and that file is gitignored and not copied by `build_space.py`.
- Run the same image locally:

```powershell
docker build -t brandpulse build/space
```

```powershell
docker run -p 7860:7860 brandpulse
```
