package batch

import (
	"errors"

	"example.org/batch/model"
)

// Debit rejects overdrawn requests.
func Debit(limit model.Limit, amount int) (int, error) {
	if amount > limit.Remaining {
		return 0, errors.New("ERR_DEBIT")
	}
	return limit.Remaining - amount, nil
}
