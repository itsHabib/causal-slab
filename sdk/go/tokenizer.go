package ecs

import "unicode/utf8"

// Tokenizer provides lossless, deterministic token IDs for a stream. Encode
// must be safe for concurrent use and return a slice owned by the caller.
// Use a separate cache salt for each model and tokenizer revision.
type Tokenizer interface {
	Encode(string) []uint32
}

// TokenizerFunc adapts a model's local encoder to Tokenizer.
type TokenizerFunc func(string) []uint32

func (f TokenizerFunc) Encode(text string) []uint32 { return f(text) }

// ByteTokenizer reproduces the original one-ID-per-UTF-8-byte plans.
type ByteTokenizer struct{}

func (ByteTokenizer) ID() string { return "byte" }

func (ByteTokenizer) Encode(text string) []uint32 {
	ids := make([]uint32, len(text))
	for i := range ids {
		ids[i] = uint32(text[i])
	}
	return ids
}

// CodeTokenizer packs short ASCII subwords and preserves all other Unicode
// scalars. Its local counts are independent of any provider's vocabulary.
type CodeTokenizer struct{}

func (CodeTokenizer) ID() string { return "code-v1" }

func upper(c byte) bool { return 'A' <= c && c <= 'Z' }
func lower(c byte) bool { return 'a' <= c && c <= 'z' }

func (CodeTokenizer) Encode(text string) []uint32 {
	ids := make([]uint32, 0, len(text)/3)
	for len(text) > 0 {
		// Up to five letters: titlecase, uppercase or lowercase, with
		// an optional leading space. Each low six-bit field is nonzero.
		tag := uint32(0x80000000)
		if text[0] == ' ' && len(text) > 1 && (upper(text[1]) || lower(text[1])) {
			text, tag = text[1:], 0xC0000000
		}
		c := text[0]
		if upper(c) || lower(c) {
			caps := upper(c) && (len(text) == 1 || !lower(text[1]))
			value := uint32(c & 63)
			n := 1
			for n < len(text) && n < 5 && (caps && upper(text[n]) || !caps && lower(text[n])) {
				value = value<<6 | uint32(text[n]&63)
				n++
			}
			ids = append(ids, tag|value)
			text = text[n:]
			continue
		}
		if '0' <= c && c <= '9' {
			var value uint32
			n := 0
			for n < len(text) && n < 3 && '0' <= text[n] && text[n] <= '9' {
				value = value<<4 | uint32(text[n]-'0'+1)
				n++
			}
			ids = append(ids, 0x10000000|value)
			text = text[n:]
			continue
		}
		if len(text) >= 2 {
			switch text[:2] {
			case "==", "!=", "<=", ">=", "+=", "*=", "/=", "-=", "=>", "->", "::", "&&", "||", "//", "**", "<<", ">>":
				ids = append(ids, 0x20000000|uint32(c)<<8|uint32(text[1]))
				text = text[2:]
				continue
			}
		}
		r, n := utf8.DecodeRuneInString(text)
		if r == utf8.RuneError && n == 1 {
			// Standalone planners can receive arbitrary Go strings. Keep
			// malformed bytes distinct from a literal replacement character.
			ids = append(ids, 0x02000000|uint32(c))
		} else {
			ids = append(ids, 0x01000000|uint32(r))
		}
		text = text[n:]
	}
	return ids
}
