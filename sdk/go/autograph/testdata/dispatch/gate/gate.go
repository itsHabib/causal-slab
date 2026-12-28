package gate

import checks "example.org/limits/v2"

func Accept(written, expected int) bool { return checks.Complete(written, expected) }

func Later(attempt int) bool { return checks.Retry(attempt) }
