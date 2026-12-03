# Deploy AutoSync on a Hugging Face Space (free, Docker)

The Space runs the repository's `Dockerfile` (CPU PyTorch, SyncNet and its weights are downloaded while the image is
built; the 1 MB model files come from `models/`). Free CPU Spaces have 16 GB RAM; they sleep when unused and the disk
is wiped on restart, so users must save their video right away.

## One time
1. Create an account at huggingface.co, then **New Space** -> SDK **Docker** -> name `autosync` -> visibility **Private**.
2. Create an access token with *write* permission: Settings -> Access Tokens.
3. In the Space: Settings -> Variables and secrets. Add (secrets): `AUTOSYNC_DEV=1` and a long random `AUTOSYNC_DEV_PASSWORD`
   (needs the developer-page password check to be in the app code, see "Developer page" below).

## Every deploy (from the project folder)
```
git remote add space https://huggingface.co/spaces/<your-hf-username>/autosync
git checkout -b space-deploy
copy deploy\huggingface\README.md README.md      # Mac/Linux: cp deploy/huggingface/README.md README.md
git add README.md
git commit -m "Space config"
git push space space-deploy:main --force
git checkout main
```
(The Space needs the YAML header at the top of ITS README.md; GitHub's README stays unchanged. Username: your HF username;
when git asks for a password, paste the access token.)

Build takes about 10-20 minutes the first time (see the Space's **Logs** tab). When it says *Running*, open the Space
link: `/` is the user page.

## Developer page
`/dev` must only be reachable by us. Keep `AUTOSYNC_DEV` unset on any public deployment, or protect `/dev` with the
password above. Never expose the full-details page without a password.

## Checks after it is up
- `/health` returns ok; `/` loads; upload a short video + audio and see the progress steps and the result.
- `/dev` is 404 or asks for the password.
