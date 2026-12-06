# Push Sonara to GitHub from your laptop

Target repo: https://github.com/YENIGALLADHEERAJ/halo-sense
Run everything in PowerShell (or Git Bash). Requires Git and Python 3.11+.

## 1. Unzip and enter the folder
```powershell
Expand-Archive sonara.zip -DestinationPath sonara
cd sonara
```
(If the zip made an extra nested folder, `cd` into the one that contains `app.py`.)

## 2. Check Git identity (commits must be yours, no co-author)
```powershell
git config user.name "Yenigalla Dheeraj"
git config user.email "YENIGALLADHEERAJ@users.noreply.github.com"
git log --format="%an <%ae>" -3
```

## 3. Make sure the remote is right
```powershell
git remote -v
git remote set-url origin https://github.com/YENIGALLADHEERAJ/halo-sense.git
```

## 4. Log in as YENIGALLADHEERAJ (only if a different account is saved)
```powershell
cmdkey /delete:git:https://github.com
```
The next push opens a browser sign-in. Sign in as **YENIGALLADHEERAJ**.

## 5. Push
```powershell
git branch -M main
git push -u origin main
```
If it says the remote has newer commits you don't have:
```powershell
git pull --rebase origin main
git push -u origin main
```

## 6. Run it locally (optional check)
```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
uvicorn app:app --port 8000
```
Open http://127.0.0.1:8000 (first start takes about 10 seconds while the model trains).

## 7. Deploy
GitHub cannot run this Python server. Use Render:
1. Go to https://render.com, sign in with GitHub.
2. New > Blueprint > pick the `halo-sense` repo. It reads `render.yaml` and deploys.
3. Every `git push` to `main` redeploys automatically.

## Future changes
```powershell
git add -A
git commit -m "your message"
git push
```
