# Public release

The release utility uses an explicit allowlist. It includes the active package,
assets, tests, documentation, the IEEE report and Overleaf source, small
measured summaries and showcase GIF. It
excludes the environment, local integration state, credentials, historical code,
intermediate experiments, LaTeX build products and full generated traces.

```bash
python -m scripts.package_release
```

Outputs are `dist/pr2-algorithmic-manipulation/` and
`dist/pr2-algorithmic-manipulation.zip`. A ZIP can be shared or extracted before
uploading the files through GitHub's web interface. Uploading only the ZIP to a
repository will not make the README or code browsable.

For a GitHub CLI installation authenticated to your own account, publish the
prepared folder with:

```bash
cd dist/pr2-algorithmic-manipulation
# Skip init/add/commit if this prepared folder is already committed.
git init -b main
git add .
git commit -m "Initial public release"
gh repo create pr2-algorithmic-manipulation --public --source=. --remote=origin --push \
  --description "Integrated PR2 manipulation: RGB-D, friction cones, Bi-RRT, MPC and Kalman slip monitoring"
```

Alternatively, create an empty public repository named
`pr2-algorithmic-manipulation` on GitHub, then follow its instructions to add the
remote and push the local `main` branch. The owner/account is selected by your
GitHub authentication. Do not put access tokens in project files.

Suggested GitHub topics: `robotics`, `mujoco`, `motion-planning`, `rrt`,
`model-predictive-control`, `kalman-filter`, `point-cloud`, `robot-manipulation`.
