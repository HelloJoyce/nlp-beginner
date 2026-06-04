# Security Policy

## Known Issue — Leaked Session Data in Git History

Commit `f965b10` ("task3") contains a **saved GitHub HTML page** that was
accidentally committed as `poetryFromTang.txt`. The page was rendered while a
user was logged in and includes:

- **IP address** of the viewer (`202.120.224.91`)
- **GitHub username** (`xpqiu`)
- Seven CSRF `authenticity_token` values
- A session nonce and WebSocket channel token

The session tokens are ephemeral and have long since expired (October 2017).
The IP address and username, however, are personally identifiable information
(PII) and will remain accessible to anyone who clones the repository until the
commit is purged from history.

### Recommended Remediation

Rewrite history with [`git filter-repo`](https://github.com/newren/git-filter-repo):

```bash
# Install git-filter-repo (pip install git-filter-repo)

# Clone a fresh mirror
git clone --mirror https://github.com/HelloJoyce/nlp-beginner.git
cd nlp-beginner.git

# Remove the problematic blob from all history
git filter-repo --path poetryFromTang.txt --invert-paths

# Re-add the current (clean) poetryFromTang.txt in a new commit, then
# force-push
git push --force
```

> **Warning:** Force-pushing rewrites history for all collaborators. Coordinate
> with anyone who has cloned or forked the repository.

After the force-push, ask GitHub Support to run garbage collection on the
repository so the old objects are fully removed from their servers.

## Reporting a Vulnerability

If you discover a security issue in this project, please open a GitHub issue
or contact the repository owner directly.
