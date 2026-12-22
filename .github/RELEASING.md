# Releasing qutip-qip

The [build workflow](https://github.com/qutip/qutip-qip/actions/workflows/build.yaml)
builds a wheel and source archive. Only runs in `qutip/qutip-qip` can publish.

## One-time setup

1. In the repository's [environment settings](https://github.com/qutip/qutip-qip/settings/environments),
   configure the `pypi` environment. Restrict deployments to release tags
   (`v*`) and any maintenance branches authorized for manual recovery.
   Consider requiring a reviewer before production deployment.
2. In [PyPI project publishing settings](https://pypi.org/manage/project/qutip-qip/settings/publishing/),
   add a GitHub [Trusted Publisher](https://docs.pypi.org/trusted-publishers/adding-a-publisher/)
   with owner `qutip`, repository `qutip-qip`, workflow filename `build.yaml`
   and environment `pypi`.
3. For optional TestPyPI uploads, configure `testpypi` separately on GitHub
   and [TestPyPI](https://test.pypi.org/). Use the same owner, repository and
   filename with environment `testpypi`.

The publishing jobs request short-lived credentials via GitHub OIDC.
After verifying the migration, retire the old project token and its
`PYPI_API_TOKEN` secret once no other workflow needs them.

## Normal release

1. Confirm the release branch has the new `VERSION`, changelog and workflow.
   Run the workflow on that branch with both inputs empty. Verify the
   `distributions` artifact contains the expected wheel and source archive.
2. [Draft a GitHub release](https://github.com/qutip/qutip-qip/releases/new)
   targeting the tested commit with tag `v<VERSION>`. Add the release notes.
   **Publishing the GitHub release starts the production PyPI upload.**
3. Check the workflow, approve the deployment if prompted, and verify both
   files on [PyPI](https://pypi.org/project/qutip-qip/#files). The workflow
   signs the files and attaches both distributions and Sigstore bundles to
   the GitHub release after PyPI succeeds.

## Manual runs

| Confirmation field | Result |
| --- | --- |
| Empty | Build and validate only |
| `test` | Upload to TestPyPI |
| Exact selected branch or tag name | Upload to PyPI. A tag run also uploads release assets. |
| Any other value | Fail without publishing |

Leave the version override empty for normal releases. Development and local
versions cannot be published. When publishing from a tag, the tag must match
the built version. If only the GitHub upload failed after PyPI succeeded,
rerun the failed job instead of publishing the same version again.
