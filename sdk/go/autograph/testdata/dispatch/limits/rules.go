package limits

func Complete(written, expected int) bool { return written == expected }

func Retry(attempt int) bool { return attempt < 3 }
