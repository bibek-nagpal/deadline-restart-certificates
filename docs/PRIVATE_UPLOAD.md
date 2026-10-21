# Initial private GitHub repository

Create an empty **private** repository named `deadline-restart-certificates` in your own GitHub account. Do not let GitHub create a second README or assign a license. This local folder already contains the project files and a validated manifest. The description/topics are in README.md.

You can add this directory through your usual Git client. With command-line Git, run the following from this folder after replacing `PRIVATE_REPOSITORY_URL` with the URL of that private repository:

```text
git init
git add .
git status --short
git commit -m "Prepare private research release"
git branch -M main
git remote add origin PRIVATE_REPOSITORY_URL
git push -u origin main
```

These commands are instructions only; no Git repository, remote or public release was created by release engineering. Review the staged inventory before committing. Git ignores future local caches/builds. The supplied archive contains only the manifest-listed release files and the manifest itself. Keep visibility private while licenses remain unassigned. A future public deposit, DOI or publication needs your separate decision; no such identifiers are invented.
