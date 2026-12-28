package autograph

import (
	"path"
	"strings"

	"github.com/itsHabib/causal-slab/sdk/go/autograph/internal/goparse"
)

type jsGraph map[string]*jsModule

type jsModule struct {
	symbols          map[string]jsDecl
	imports, exports map[string]binding
	receivers        map[string]string
	stars            []string
}

type binding struct {
	source, name string
}

type jsDecl struct {
	id, sum string
	refs    map[string]bool
}

var jsExtensions = []string{".ts", ".tsx", ".js", ".jsx", ".mts", ".mjs", ".cts", ".cjs"}

// Match only local, relative modules. An explicit emitted extension can
// refer to the corresponding TypeScript input in a source checkout.
func (g jsGraph) target(file, spec string) string {
	if !strings.HasPrefix(spec, "./") && !strings.HasPrefix(spec, "../") {
		return ""
	}
	stem := path.Join(path.Dir(file), spec)
	if g[stem] != nil {
		return stem
	}
	ext := path.Ext(stem)
	alternatives := map[string][]string{".js": {".ts", ".tsx"}, ".jsx": {".tsx"}, ".mjs": {".mts"}, ".cjs": {".cts"}}
	for _, suffix := range alternatives[ext] {
		if name := strings.TrimSuffix(stem, ext) + suffix; g[name] != nil {
			return name
		}
	}
	for _, base := range []string{stem, path.Join(stem, "index")} {
		for _, suffix := range jsExtensions {
			if name := base + suffix; g[name] != nil {
				return name
			}
		}
	}
	return ""
}

type jsLookup struct {
	file, name string
	external   bool
}

// A local use can see its module's lexical bindings. At a module boundary
// resolve exports only, following aliases and re-exports with a cycle guard.
func (g jsGraph) lookup(file, name string) string {
	todo := []jsLookup{{file, name, false}}
	seen := map[jsLookup]bool{}
	expanded := map[binding]bool{}
	for len(todo) > 0 {
		key := todo[len(todo)-1]
		todo = todo[:len(todo)-1]
		if key.name == "" || seen[key] || g[key.file] == nil {
			continue
		}
		seen[key] = true
		m := g[key.file]
		bindings := m.imports
		if key.external {
			bindings = m.exports
		} else if d, ok := m.symbols[key.name]; ok && !strings.HasPrefix(d.id, testPrefix) {
			return d.id
		}
		head, tail, _ := strings.Cut(key.name, ".")
		if receiver := m.receivers[head]; !key.external && tail != "" && receiver != "" {
			// A cyclic re-export through a constructed receiver can grow
			// the member suffix on every hop, defeating a full-key guard.
			here := binding{key.file, head}
			if expanded[here] {
				continue
			}
			expanded[here] = true
			qualified := receiver + "." + tail
			if d, ok := m.symbols[qualified]; ok && !strings.HasPrefix(d.id, testPrefix) {
				return d.id
			}
			head, tail, _ = strings.Cut(qualified, ".")
		}
		ref, ok := bindings[head]
		if !ok {
			if key.external && key.name != "default" {
				for _, spec := range m.stars {
					todo = append(todo, jsLookup{g.target(key.file, spec), key.name, true})
				}
			}
			continue
		}
		target := key.file
		if ref.source != "" {
			target = g.target(key.file, ref.source)
		}
		member := strings.Trim(ref.name+"."+tail, ".")
		if ref.name == "*" {
			// CommonJS require may bind either a function or a namespace.
			member = tail
			if member == "" {
				member = "default"
			}
		}
		todo = append(todo, jsLookup{target, member, ref.source != ""})
	}
	return ""
}

func (g jsGraph) resolve(symbols map[string]Symbol) {
	for file, module := range g {
		resolved := map[string]string{}
		for _, d := range module.symbols {
			calls := map[string]bool{}
			var bindings []string
			for name := range d.refs {
				target, ok := resolved[name]
				if !ok {
					target = g.lookup(file, name)
					resolved[name] = target
				}
				if target != "" && target != d.id {
					calls[target] = true
					bindings = append(bindings, "#"+quote(name)+"="+target)
				}
			}
			symbols[d.id] = Symbol{Digest: goparse.BoundDigest(d.sum, bindings), Calls: sortedKeys(calls)}
		}
	}
}
