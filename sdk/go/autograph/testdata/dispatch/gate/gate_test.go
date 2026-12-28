package gate_test

import (
	"testing"

	"example.org/dispatch/gate"
)

func TestShortReply(t *testing.T) {
	if gate.Accept(5, 20) {
		t.Fatal("a partial reply was accepted")
	}
}

func TestRetry(t *testing.T) {
	if gate.Later(3) {
		t.Fatal("expected a retry limit")
	}
}
