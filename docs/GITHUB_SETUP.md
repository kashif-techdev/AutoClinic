# GitHub repository setup

Apply these settings in the GitHub repository settings after the foundation pull
request is merged. The owner is a solo developer; required status checks plus personal
review are used instead of mandatory approving reviews.

## Protect `main`

Create a repository ruleset targeting the default branch (`main`) and enable:

- Require a pull request before merging.
- Do not require approving reviews; the repository owner cannot approve their own PR.
- Require the branch to be up to date before merging.
- Require all conversations to be resolved.
- Require linear history and allow squash merging only.
- Block force pushes and branch deletion.
- Do not allow direct pushes, including administrator bypass.
- Require these status checks after they have appeared on the first CI run:
  `lint`, `typecheck`, `test-backend`, `test-web`, `docker-build`, and `codeql`.
  GitHub may display a workflow prefix with a job name; select the exact check names
  shown on the pull request's Checks tab.
- Delete head branches automatically after merge in repository settings.

## Enable repository security features

In **Settings → Code security and analysis**, enable:

- Secret scanning and push protection.
- Dependabot alerts and Dependabot security updates.
- Private vulnerability reporting.

Keep GitHub Actions permissions restricted to read-only by default. Workflows that
publish security results should request only the additional permissions they need.

## Labels and ownership

- Create the labels listed in `.github/labels.yml` (or use an approved labels
  synchronization tool).
- Confirm `.github/CODEOWNERS` names the repository owner as the default code owner.
