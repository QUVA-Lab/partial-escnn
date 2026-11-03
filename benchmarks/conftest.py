# The test_*.py files here are standalone scripts (``python test_x.py``), not pytest modules: the
# pytest suite is in tests/. Keep pytest from collecting them when pointed at this directory.
collect_ignore_glob = ["test_*.py", "bench*.py"]
