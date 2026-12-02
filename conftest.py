"""Makes the repository root importable for pytest (packages: scripts, embeddings, linker, ...)."""

# The built Zenodo package folders (git-ignored) carry their own copy of the CQ suite, run from inside them.
collect_ignore_glob = ["release/v1.2*"]
