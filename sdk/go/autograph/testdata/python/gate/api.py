from limits import rules as checks


def accept(written, expected):
    return checks.complete(written, expected)


def later(attempt):
    return checks.retry(attempt)
