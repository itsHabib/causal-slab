package autograph

import (
	"strings"
	"unicode"
	"unicode/utf8"
)

// Tokens retain byte offsets for exact declaration digests. Opening
// delimiters point at their matching closer, so declaration scans can skip
// a group and later read its contents for references.
type jsToken struct {
	text              string
	start, end, close int
	ident             bool
}

func regexPosition(word string) bool {
	switch word {
	case "", "=", "(", "[", "{", ":", ";", ",", "!", "?", "|", "&", "=>", "return", "throw", "case":
		return true
	}
	return false
}

func jsLiteralEnd(src string, pos int, delim byte) int {
	inClass := false
	for pos < len(src) {
		c := src[pos]
		if c == '\\' {
			pos += 2
			continue
		}
		if c == delim && !inClass {
			return pos + 1
		}
		if delim == '\x60' && strings.HasPrefix(src[pos:], "${") {
			return pos
		}
		if delim == '/' && (c == '[' || c == ']') {
			inClass = c == '['
		}
		if (c == '\r' || c == '\n') && delim != '\x60' {
			break
		}
		pos++
	}
	return -1
}

func lexJS(src string) ([]jsToken, bool) {
	var tokens []jsToken
	var stack []int
	resume := false
	prev := ""
	for i := 0; i < len(src); {
		start, c := i, src[i]
		r, width := utf8.DecodeRuneInString(src[i:])
		ident := false
		switch {
		case resume || c == '\x60':
			// Keep literal text opaque, but lex interpolated code normally.
			j := i
			if !resume {
				j++
			}
			i = jsLiteralEnd(src, j, '\x60')
			if i < 0 {
				return nil, false
			}
			interpolates := strings.HasPrefix(src[i:], "${")
			text := "\x60"
			if !resume && !interpolates {
				text = src[start:i]
			}
			resume = false
			tokens = append(tokens, jsToken{text: text, start: start, end: i})
			prev = text
			if !interpolates {
				continue
			}
			start, i = i, i+2
		case unicode.IsSpace(r) || r == '\ufeff':
			i += width
			continue
		case strings.HasPrefix(src[i:], "//") || i == 0 && strings.HasPrefix(src, "#!"):
			j := strings.IndexByte(src[i:], '\n')
			if j < 0 {
				i = len(src)
			} else {
				i += j + 1
			}
			continue
		case strings.HasPrefix(src[i:], "/*"):
			j := strings.Index(src[i+2:], "*/")
			if j < 0 {
				return nil, false
			}
			i += j + 4
			continue
		case c == '"' || c == '\'' || c == '/' && regexPosition(prev):
			i = jsLiteralEnd(src, i+1, c)
			if i < 0 {
				return nil, false
			}
			for c == '/' && i < len(src) && src[i] >= 'a' && src[i] <= 'z' {
				i++
			}
		case unicode.IsLetter(r) || unicode.IsDigit(r) || r == '$' || r == '_':
			ident = !unicode.IsDigit(r)
			i += width
			for i < len(src) {
				r, width = utf8.DecodeRuneInString(src[i:])
				if !unicode.IsLetter(r) && !unicode.IsDigit(r) && !unicode.IsMark(r) && r != '$' && r != '_' {
					break
				}
				i += width
			}
		case strings.HasPrefix(src[i:], "=>") || strings.HasPrefix(src[i:], "?."):
			i += 2
		case strings.HasPrefix(src[i:], "..."):
			i += 3
		default:
			i += width
		}
		word := src[start:i]
		if word == "${" {
			word = "{"
		}
		switch word {
		case "(", "{", "[":
			stack = append(stack, len(tokens))
		case ")", "}", "]":
			if len(stack) == 0 {
				return nil, false
			}
			j := stack[len(stack)-1]
			stack = stack[:len(stack)-1]
			open := &tokens[j]
			if strings.IndexByte("({[", open.text[0]) != strings.IndexByte(")}]", word[0]) {
				return nil, false
			}
			open.close = len(tokens)
			resume = open.end-open.start == 2
		}
		tokens = append(tokens, jsToken{text: word, start: start, end: i, ident: ident})
		prev = word
	}
	return tokens, len(stack) == 0 && !resume
}

var unquoteJS = strings.NewReplacer("\\'", "'", "\\\"", "\"", "\\\x60", "\x60", "\\\\", "\\")

func literal(word string) string {
	if len(word) < 2 || !strings.ContainsRune("'\"\x60", rune(word[0])) || word[0] != word[len(word)-1] {
		return ""
	}
	return unquoteJS.Replace(word[1 : len(word)-1])
}
