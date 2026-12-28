def complete(written, expected):
    return written == expected


def retry(attempt):
    return attempt < 3
