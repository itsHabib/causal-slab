package autograph

import (
	"slices"
	"strings"
)

// The structural scanner recognizes declarations, module clauses, and test
// callbacks. It does not run a JS engine or resolve computed property names.
type jsParser struct {
	file, src string
	t         []jsToken
	m         *jsModule
	tests     map[string]jsDecl
	failed    bool
}

func (g jsGraph) parse(file string, src []byte) bool {
	p := jsParser{
		file: file, src: string(src), tests: map[string]jsDecl{},
		m: &jsModule{
			symbols:   map[string]jsDecl{},
			receivers: map[string]string{},
			imports:   map[string]binding{},
			exports:   map[string]binding{},
		},
	}
	var ok bool
	p.t, ok = lexJS(p.src)
	if !ok {
		return false
	}
	p.region(0, len(p.t), "")
	if p.failed {
		return false
	}
	// Test titles are labels, never bindings. Qualify a title only when
	// a real same-file declaration already owns that body key.
	for title, test := range p.tests {
		if _, clash := p.m.symbols[title]; clash {
			title = "test > " + title
			if _, duplicate := p.tests[title]; duplicate {
				return false
			}
			test.id = symbolID(file, title, true)
		}
		p.m.symbols[title] = test
	}
	g[file] = p.m
	return true
}

func (p *jsParser) word(i int) string {
	if i < 0 || i >= len(p.t) {
		return ""
	}
	return p.t[i].text
}

func (p *jsParser) ident(i int) bool {
	return i >= 0 && i < len(p.t) && p.t[i].ident
}

func (p *jsParser) skip(i int) int {
	if i < len(p.t) && p.t[i].close > i {
		return p.t[i].close + 1
	}
	return i + 1
}

func (p *jsParser) find(i, end int, words ...string) int {
	for i < end && !slices.Contains(words, p.word(i)) {
		i = p.skip(i)
	}
	return min(i, end)
}

// Skip nested type arguments in a declaration header. A brace inside
// Promise<{id:number}> or a generic constraint cannot start a function.
func (p *jsParser) typeEnd(i, end int) int {
	depth := 0
	for ; i < end; i = p.skip(i) {
		switch p.word(i) {
		case "<":
			depth++
		case ">":
			depth--
			if depth == 0 {
				return i + 1
			}
		}
	}
	p.failed = true
	return end
}

func (p *jsParser) header(i, end int, words ...string) int {
	for i < end && !slices.Contains(words, p.word(i)) {
		if p.word(i) == "<" {
			i = p.typeEnd(i, end)
		} else {
			i = p.skip(i)
		}
	}
	return min(i, end)
}

func (p *jsParser) statement(start, end int) int {
	for i := start; i < end; i = p.skip(i) {
		if p.word(i) == ";" {
			return i + 1
		}
		if i == start || !p.ident(i) || !strings.ContainsAny(p.src[p.t[i-1].end:p.t[i].start], "\n\r") {
			continue
		}
		// At a line break, a fresh declaration or call starts a new
		// statement unless the previous line requires a continuation.
		switch p.word(i - 1) {
		case "=", "=>", ",", ".", "?.", ":", "?", "|", "&", "+", "-", "await", "new", "async", "const", "let", "var":
			continue
		}
		switch p.word(i) {
		case "import", "export", "function", "class", "async", "let", "const", "var", "test", "it", "suite", "describe":
			return i
		}
		switch p.word(i + 1) {
		case "(", "=", ".":
			return i
		}
	}
	return end
}

func (p *jsParser) declare(name string, start, end int, refs map[string]bool, test bool) {
	symbols := p.m.symbols
	if test {
		symbols = p.tests
	}
	if _, duplicate := symbols[name]; duplicate || name == "" || end <= start || end > len(p.t) {
		p.failed = true
		return
	}
	body := p.src[p.t[start].start:p.t[end-1].end]
	symbols[name] = jsDecl{symbolID(p.file, name, test), digest([]byte(body)), refs}
}

func (p *jsParser) region(i, end int, suite string) {
	for i < end && !p.failed {
		start := i
		switch {
		case p.word(i) == "import" && p.word(i+1) != "(" && p.word(i+1) != ".":
			i = p.clause(i, end)
			continue
		case p.word(i) == "module" && p.word(i+1) == "." && p.word(i+2) == "exports":
			i = p.commonJS(i, i+2, end)
			continue
		case p.word(i) == "exports" && p.word(i+1) == ".":
			i = p.commonJS(i, i, end)
			continue
		}
		if next := p.test(i, end, suite); next > i {
			i = next
			continue
		}
		exported := p.word(i) == "export"
		if exported {
			switch p.word(i + 1) {
			case "{", "*", "type":
				i = p.clause(i, end)
				continue
			}
			i++
		}
		def := exported && p.word(i) == "default"
		if def {
			i++
		}
		if p.word(i) == "async" && p.word(i+1) == "function" {
			i++
		}
		var name string
		switch p.word(i) {
		case "declare":
			i = p.statement(i+1, end)
			continue
		case "function":
			name, i = p.function(start, i+1, end, "", def)
		case "class":
			name, i = p.class(start, i+1, end, def)
		case "const", "let", "var":
			i = p.variable(start, i, end, exported)
			continue
		default:
			if !def {
				i = p.skip(i)
				continue
			}
			stop := p.statement(i, end)
			name = p.word(i)
			if !p.ident(i) || name == "true" || name == "false" || name == "null" ||
				i+1 != stop && p.word(i+1) != ";" {
				name = "default"
				p.declare(name, start, stop, p.valueRefs(i, stop, ""), false)
			}
			i = stop
		}
		if exported {
			as := name
			if def {
				as = "default"
			}
			p.m.exports[as] = binding{"", name}
		}
	}
}

func (p *jsParser) test(start, end int, suite string) int {
	kind := p.word(start)
	if b, ok := p.m.imports[kind]; ok && slices.Contains([]string{"test", "it", "describe", "suite"}, b.name) {
		kind = b.name
	}
	if !slices.Contains([]string{"test", "it", "describe", "suite"}, kind) || p.word(start-1) == "." || p.word(start-1) == "?." {
		return 0
	}
	i := start + 1
	for p.word(i) == "." {
		switch p.word(i + 1) {
		case "only", "skip", "todo", "concurrent":
			i += 2
		case "each":
			if p.word(i+2) != "(" {
				return 0
			}
			i = p.skip(i + 2)
		default:
			return 0
		}
	}
	if p.word(i) != "(" || i >= end {
		return 0
	}
	title := literal(p.word(i + 1))
	if title == "" {
		return 0
	}
	last := p.t[i].close
	if kind == "describe" || kind == "suite" {
		if body := p.find(i+2, last, "{"); body < last {
			p.region(body+1, p.t[body].close, suite+title+" > ")
		}
	} else {
		refs := p.refs(i+2, last, -1, "")
		for name := range p.refs(start+1, i, -1, "") {
			refs[name] = true // includes the table passed to test.each(cases)
		}
		p.declare(suite+title, start, last+1, refs, true)
	}
	return last + 1
}

// Use the same binding reader for named imports, re-exports, and object
// destructuring in CommonJS.
func (p *jsParser) bindings(left int, set func(name, alias string)) {
	last := p.t[left].close
	for i := left + 1; i < last; i = p.find(i, last, ",") + 1 {
		name := p.word(i)
		if name == "type" || !p.ident(i) {
			continue
		}
		as := name
		if p.word(i+1) == "as" || p.word(i+1) == ":" {
			as = p.word(i + 2)
		}
		set(name, as)
	}
}

func (p *jsParser) clause(start, end int) int {
	i := start + 1
	if literal(p.word(i)) != "" {
		return i + 1
	}
	if p.word(i) == "type" {
		return p.statement(i, end)
	}
	if p.word(start) == "import" {
		from := p.find(i, end, "from", ";")
		spec := literal(p.word(from + 1))
		if from >= end || p.word(from) != "from" || spec == "" {
			p.failed = true
			return end
		}
		if p.ident(i) {
			p.m.imports[p.word(i)] = binding{spec, "default"}
			i++
			if p.word(i) == "," {
				i++
			}
		}
		switch p.word(i) {
		case "*":
			p.m.imports[p.word(i+2)] = binding{spec, ""}
		case "{":
			p.bindings(i, func(name, as string) { p.m.imports[as] = binding{spec, name} })
		}
		return from + 2
	}
	next := p.skip(i)
	if p.word(next) == "as" {
		next += 2
	}
	spec := ""
	if p.word(next) == "from" {
		spec = literal(p.word(next + 1))
		if spec == "" {
			p.failed = true
		}
		next += 2
	}
	if p.word(i) == "{" {
		p.bindings(i, func(name, as string) { p.m.exports[as] = binding{spec, name} })
	} else if p.word(i+1) == "as" {
		p.m.exports[p.word(i+2)] = binding{spec, ""}
	} else if spec != "" {
		p.m.stars = append(p.m.stars, spec)
	}
	return next
}

func (p *jsParser) commonJS(start, i, stop int) int {
	name, value := "default", i+2
	if p.word(i+1) == "." && p.word(i+3) == "=" {
		name, value = p.word(i+2), i+4
	} else if p.word(i+1) != "=" {
		return start + 1
	}
	end := p.statement(i, stop)
	if name == "default" && p.word(value) == "{" {
		p.bindings(value, func(key, target string) { p.m.exports[key] = binding{"", target} })
	} else if p.ident(value) && (value+1 == end || p.word(value+1) == ";") {
		p.m.exports[name] = binding{"", p.word(value)}
	} else {
		p.declare(name, start, end, p.valueRefs(value, end, ""), false)
		p.m.exports[name] = binding{"", name}
	}
	return end
}

func (p *jsParser) variable(start, pos, stop int, exported bool) int {
	end := p.statement(pos, stop)
	left := pos + 1
	eq := p.find(left, end, "=")
	if eq == end && p.word(pos) == "const" {
		p.failed = true
	}
	for eq < end {
		from := eq + 1
		comma := p.find(from, end, ",")
		// A comma in a generic type argument is not a new binding.
		for comma < end && !(p.ident(comma+1) && (p.word(comma+2) == "=" || p.word(comma+2) == ":")) {
			comma = p.find(comma+1, end, ",")
		}
		if from >= comma || p.word(from) == ";" {
			p.failed = true
			return end
		}
		name := p.word(left)
		if p.word(from) == "require" && p.word(from+1) == "(" && literal(p.word(from+2)) != "" {
			source := literal(p.word(from + 2))
			if name == "{" {
				p.bindings(left, func(key, as string) { p.m.imports[as] = binding{source, key} })
			} else if p.ident(left) {
				member := "*"
				if p.word(from+4) == "." {
					member = p.word(from + 5)
				}
				p.m.imports[name] = binding{source, member}
			}
		} else if p.ident(left) {
			if p.word(from) == "new" {
				p.m.receivers[name] = p.receiver(from + 1)
			}
			p.declare(name, start, comma, p.valueRefs(from, comma, ""), false)
			if exported {
				p.m.exports[name] = binding{"", name}
			}
		}
		start, left = comma+1, comma+1
		eq = p.find(left, end, "=")
	}
	return end
}

func (p *jsParser) function(start, pos, stop int, owner string, def bool) (string, int) {
	if p.word(pos) == "*" {
		pos++
	}
	name := p.word(pos)
	if !p.ident(pos) && def {
		name = "default"
	}
	args := p.header(pos, stop, "(", ";", "{")
	if !p.ident(pos) && !def || args >= stop || p.word(args) != "(" {
		p.failed = true
		return "", stop
	}
	body := p.header(p.skip(args), stop, "{", ";")
	if p.word(body) == "{" && p.word(p.skip(body)) == "{" {
		body = p.skip(body) // structural return type
	}
	if body >= stop {
		p.failed = true
		return "", stop
	}
	if p.word(body) == ";" {
		return name, body + 1 // overload signature
	}
	key := name
	if owner != "" {
		key = owner + "." + name
	}
	end := p.skip(body)
	p.declare(key, start, end, p.refs(body+1, end-1, args, owner), false)
	return name, end
}

func (p *jsParser) class(start, pos, stop int, def bool) (string, int) {
	name := p.word(pos)
	if !p.ident(pos) && def {
		name = "default"
	}
	body := p.header(pos, stop, "{", ";")
	if !p.ident(pos) && !def || body >= stop || p.word(body) != "{" {
		p.failed = true
		return "", stop
	}
	refs := p.refs(pos+1, body, -1, "")
	last := p.t[body].close
	modifiers := []string{"static", "async", "public", "private", "protected", "get", "set", "override"}
	for i := body + 1; i < last && !p.failed; {
		first := i
		for slices.Contains(modifiers, p.word(i)) && p.word(i+1) != "(" {
			i++
		}
		arg := p.header(i, last, "(", "=", ";", "{")
		if arg < last && p.word(arg) == "(" && p.ident(i) {
			method, end := p.function(first, i, last, name, false)
			if method == "constructor" {
				refs[name+".constructor"] = true
			}
			i = end
		} else if arg < last && p.word(arg) == "=" && p.ident(i) {
			end := p.statement(arg, last)
			p.declare(name+"."+p.word(i), first, end, p.valueRefs(arg+1, end, name), false)
			i = end
		} else if p.word(arg) == "{" {
			i = p.skip(arg)
		} else {
			i = p.statement(arg, last)
		}
	}
	// A method is its own body. An edit to it cannot change the digest of
	// the class header or invalidate callers of an unrelated method.
	p.declare(name, start, body+1, refs, false)
	return name, last + 1
}

func (p *jsParser) receiver(pos int) string {
	name := p.word(pos)
	for p.word(pos+1) == "." && p.ident(pos+2) {
		name += "." + p.word(pos+2)
		pos += 2
	}
	return name
}

func (p *jsParser) valueRefs(start, end int, owner string) map[string]bool {
	args := start
	if p.word(args) == "async" {
		args++
	}
	if p.word(args) == "<" {
		args = p.typeEnd(args, end)
	}
	if p.word(args) == "(" && (p.word(p.skip(args)) == "=>" || p.word(p.skip(args)) == ":") {
		return p.refs(p.skip(args)+1, end, args, owner)
	}
	if p.ident(args) && p.word(args+1) == "=>" {
		return p.refs(args+2, end, args, owner)
	}
	return p.refs(start, end, -1, owner)
}

// Resolve direct value references, qualified calls, and simple class
// receivers. Unknown local bindings hide a same-named module import.
func (p *jsParser) refs(start, end, params int, owner string) map[string]bool {
	locals := map[string]string{}
	refs := map[string]bool{}
	if owner != "" {
		locals["this"] = owner
	}
	if params >= 0 && p.word(params) != "(" {
		locals[p.word(params)] = ""
	} else if params >= 0 {
		last := p.t[params].close
		for i := params + 1; i < last; {
			if p.ident(i) {
				locals[p.word(i)] = ""
				if p.word(i+1) == ":" && p.ident(i+2) {
					locals[p.word(i)] = p.receiver(i + 2)
				}
			}
			comma := p.find(i, last, ",")
			if eq := p.find(i, comma, "="); eq < comma {
				for name := range p.refs(eq+1, comma, -1, "") {
					refs[name] = true
				}
			}
			i = comma + 1
		}
	}
	for i := start; i < end; i++ {
		switch p.word(i) {
		case "const", "let", "var":
			if p.ident(i + 1) {
				locals[p.word(i+1)] = ""
				if p.word(i+2) == "=" && p.word(i+3) == "new" {
					locals[p.word(i+1)] = p.receiver(i + 4)
				}
			}
		}
	}
	// Nested arrow parameters shadow imports only until their callback ends.
	hiddenUntil := map[string]int{}
	for i := start; i < end; i++ {
		prev, name := p.word(i-1), p.word(i)
		if arrow := p.skip(i); (name == "(" || p.ident(i)) && arrow < end && p.word(arrow) == "=>" {
			body := arrow + 1
			limit := p.skip(body)
			if p.word(body) != "{" {
				limit = p.find(body, end, ",", ";", ")", "]", "}")
			}
			arg := i
			if name == "(" {
				arg++
			}
			for ; arg < arrow; arg = p.find(arg, arrow, ",") + 1 {
				if p.ident(arg) {
					key := p.word(arg)
					hiddenUntil[key] = max(hiddenUntil[key], limit)
				}
			}
		}
		if i < hiddenUntil[name] {
			continue
		}
		if !p.ident(i) || prev == "." || prev == "?." || p.word(i+1) == ":" && (prev == "{" || prev == ",") {
			continue
		}
		if receiver, local := locals[name]; local {
			if receiver == "" {
				continue
			}
			name = receiver
		} else {
			binding, imported := p.m.imports[name]
			namespace := imported && (binding.name == "" || binding.name == "*")
			if !namespace || p.word(i+1) != "." && p.word(i+1) != "?." {
				refs[name] = true
			}
		}
		for j := i + 1; j < end; j += 2 {
			if p.word(j) == "(" {
				j = p.skip(j)
			}
			if p.word(j) != "." && p.word(j) != "?." || !p.ident(j+1) {
				break
			}
			name += "." + p.word(j+1)
			refs[name] = true
		}
	}
	return refs
}
