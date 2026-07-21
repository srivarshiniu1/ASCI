def pytest_configure(config):
    config.addinivalue_line(
        "markers",
        "slow: end-to-end fits that run the optimizer; deselect with -m 'not slow'",
    )
