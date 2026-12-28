// Package goparse resolves local Go definitions without building the target
// project. Both the native SDK and the Python pipe adapter use this parser.
package goparse

import (
	"crypto/sha256"
	"fmt"
	"go/ast"
	"go/parser"
	"go/token"
	"go/types"
	"path"
	"slices"
	"strconv"
	"strings"
	"unicode"
	"unicode/utf8"
)

// Symbol lists the digest of a declaration and its local dependencies.
// Calls includes first-class value references as well as direct calls.
type Symbol struct {
	Digest string   `json:"digest"`
	Calls  []string `json:"calls"`
}

func sortedKeys[T any](m map[string]T) []string {
	keys := make([]string, 0, len(m))
	for key := range m {
		keys = append(keys, key)
	}
	slices.Sort(keys)
	return keys
}

func Digest(data []byte) string { return fmt.Sprintf("sha256:%x", sha256.Sum256(data)) }

// BoundDigest preserves which reference selected which declaration, even
// when an import edit only permutes an otherwise unchanged set of targets.
func BoundDigest(sum string, bindings []string) string {
	if len(bindings) == 0 {
		return sum
	}
	slices.Sort(bindings)
	return Digest([]byte(sum + "\n" + strings.Join(bindings, "\n")))
}

// Match quote(..., safe="/") across SDKs.
func Quote(text string) string {
	const hex = "0123456789ABCDEF"
	var out strings.Builder
	for i := 0; i < len(text); i++ {
		c := text[i]
		if 'a' <= c && c <= 'z' || 'A' <= c && c <= 'Z' || '0' <= c && c <= '9' || strings.IndexByte("/-._~", c) >= 0 {
			out.WriteByte(c)
		} else {
			out.WriteByte('%')
			out.WriteByte(hex[c>>4])
			out.WriteByte(hex[c&15])
		}
	}
	return out.String()
}

func SymbolID(file, name string, test bool) string {
	prefix := "auto:symbol:"
	if test {
		prefix = "auto:test:"
	}
	return prefix + Quote(file) + "#" + Quote(name)
}

// One shared FileSet gives each definition a unique position, including
// methods with the same name on different receivers and packages. The
// importer below only returns packages parsed in this scan.
type Graph struct {
	files       *token.FileSet
	modules     map[string]string
	packages    map[string]*goPackage
	imports     map[string]*goPackage
	definitions map[token.Pos]string
	info        types.Info
}

type goPackage struct {
	dir, name, importPath string
	files                 []*ast.File
	decls                 []goDecl
	checked               *types.Package
	checking              bool
}

type goDecl struct {
	id, sum string
	pos     token.Pos
	node    ast.Node
}

func New() *Graph {
	return &Graph{
		files: token.NewFileSet(), modules: make(map[string]string),
		packages: make(map[string]*goPackage), imports: make(map[string]*goPackage),
		definitions: make(map[token.Pos]string),
		info:        types.Info{Uses: make(map[*ast.Ident]types.Object)},
	}
}

func (g *Graph) Module(dir string, data []byte) {
	for _, line := range strings.Split(string(data), "\n") {
		fields := strings.Fields(strings.TrimPrefix(line, "\ufeff"))
		if len(fields) >= 2 && fields[0] == "module" {
			name := fields[1]
			if value, err := strconv.Unquote(name); err == nil {
				name = value
			}
			g.modules[dir] = name
			return
		}
	}
}

func (g *Graph) packagePath(dir string) (string, bool) {
	for root := dir; ; root = path.Dir(root) {
		if name := g.modules[root]; name != "" {
			tail := strings.TrimPrefix(dir, root+"/")
			if root == dir {
				tail = ""
			}
			return path.Join(name, tail), true
		}
		if root == "." {
			return dir, false
		}
	}
}

func receiver(expr ast.Expr) string {
	switch e := ast.Unparen(expr).(type) {
	case *ast.Ident:
		return e.Name
	case *ast.IndexExpr:
		return receiver(e.X)
	case *ast.IndexListExpr:
		return receiver(e.X)
	case *ast.StarExpr:
		return receiver(e.X)
	}
	return ""
}

func goTest(name string) bool {
	for _, prefix := range []string{"Test", "Benchmark", "Example", "Fuzz"} {
		if rest, ok := strings.CutPrefix(name, prefix); ok {
			r, _ := utf8.DecodeRuneInString(rest)
			return !unicode.IsLower(r)
		}
	}
	return false
}

func (g *Graph) Parse(file string, src []byte) bool {
	tree, err := parser.ParseFile(g.files, file, src, parser.SkipObjectResolution)
	if err != nil {
		return false
	}
	f := g.files.File(tree.Pos())
	var decls []goDecl
	seen := map[string]bool{}
	add := func(id *ast.Ident, name string, node ast.Node, test bool) bool {
		if id.Name == "_" {
			return true
		}
		if seen[name] {
			return false
		}
		seen[name] = true
		sum := Digest(src[f.Offset(node.Pos()):f.Offset(node.End())])
		decls = append(decls, goDecl{SymbolID(file, name, test), sum, id.Pos(), node})
		return true
	}
	initCount := 0
	for _, decl := range tree.Decls {
		switch d := decl.(type) {
		case *ast.FuncDecl:
			name := d.Name.Name
			if d.Recv != nil {
				if len(d.Recv.List) != 1 {
					return false
				}
				base := receiver(d.Recv.List[0].Type)
				if base == "" {
					return false
				}
				name = base + "." + name
			} else if name == "init" {
				initCount++
				if initCount > 1 {
					name += "#" + strconv.Itoa(initCount)
				}
			}
			test := d.Recv == nil && strings.HasSuffix(file, "_test.go") && goTest(name)
			if !add(d.Name, name, d, test) {
				return false
			}
		case *ast.GenDecl:
			var initializer *ast.ValueSpec
			var repeated string
			var iotaUsed bool
			for index, spec := range d.Specs {
				var node ast.Node = spec
				if len(d.Specs) == 1 {
					node = d
				}
				switch s := spec.(type) {
				case *ast.TypeSpec:
					if !add(s.Name, s.Name.Name, node, false) {
						return false
					}
				case *ast.ValueSpec:
					if d.Tok == token.CONST && len(s.Values) > 0 {
						initializer, iotaUsed = s, false
						start := s.Values[0].Pos()
						if s.Type != nil {
							start = s.Type.Pos()
						}
						repeated = Digest(src[f.Offset(start):f.Offset(s.End())])
						ast.Inspect(s, func(n ast.Node) bool {
							if id, ok := n.(*ast.Ident); ok && id.Name == "iota" {
								iotaUsed = true
							}
							return !iotaUsed
						})
					}
					for _, id := range s.Names {
						if !add(id, id.Name, node, false) {
							return false
						}
						if d.Tok != token.CONST || id.Name == "_" {
							continue
						}
						if initializer == nil {
							return false
						}
						decl := &decls[len(decls)-1]
						if initializer != s {
							// Go repeats the most recent initializer, including
							// its type and dependencies, for omitted values.
							decl.node = initializer
							decl.sum = Digest([]byte(decl.sum + "\n" + repeated))
						}
						if iotaUsed {
							decl.sum = Digest([]byte(decl.sum + "\niota=" + strconv.Itoa(index)))
						}
					}
				}
			}
		}
	}
	dir, name := path.Dir(file), tree.Name.Name
	key := dir + "\x00" + name
	p := g.packages[key]
	if p == nil {
		p = &goPackage{dir: dir, name: name}
		g.packages[key] = p
	}
	p.files = append(p.files, tree)
	p.decls = append(p.decls, decls...)
	for _, d := range decls {
		g.definitions[d.pos] = d.id
	}
	return true
}

func (g *Graph) Resolve(symbols map[string]Symbol) {
	keys := sortedKeys(g.packages)
	for _, key := range keys {
		p := g.packages[key]
		p.importPath, _ = g.packagePath(p.dir)
		if _, externalTest := g.packages[p.dir+"\x00"+strings.TrimSuffix(p.name, "_test")]; strings.HasSuffix(p.name, "_test") && externalTest {
			p.importPath += "_test"
		}
		if _, duplicate := g.imports[p.importPath]; duplicate {
			g.imports[p.importPath] = nil // ambiguous package
		} else {
			g.imports[p.importPath] = p
		}
	}
	for _, key := range keys {
		p := g.packages[key]
		g.check(p)
		for _, d := range p.decls {
			calls := map[string]bool{}
			var bindings []string
			ast.Inspect(d.node, func(n ast.Node) bool {
				if ident, ok := n.(*ast.Ident); ok {
					if obj := g.info.Uses[ident]; obj != nil {
						if target := g.definitions[obj.Pos()]; target != "" && target != d.id {
							calls[target] = true
							bindings = append(bindings, strconv.Itoa(int(ident.Pos()-d.node.Pos()))+"="+target)
						}
					}
				}
				return true
			})
			symbols[d.id] = Symbol{Digest: BoundDigest(d.sum, bindings), Calls: sortedKeys(calls)}
		}
	}
}

func (g *Graph) check(p *goPackage) *types.Package {
	if p.checked == nil {
		p.checking = true
		// Syntax is checked above. Keep the resolver's exact object bindings
		// even when external types or build-specific names are unavailable.
		config := types.Config{Importer: g, DisableUnusedImportCheck: true, Error: func(error) {}}
		p.checked, _ = config.Check(p.importPath, g.files, p.files, &g.info)
		p.checking = false
	}
	return p.checked
}

// Import implements types.Importer. No go command, downloads, cgo or
// filesystem lookups are involved, even for packages outside the tree.
func (g *Graph) Import(name string) (*types.Package, error) {
	p, found := g.imports[name]
	if !found {
		// Standalone fixtures and subtrees can lack a go.mod. Match the
		// longest directory suffix only when no module owns that directory.
		for suffix := name; ; {
			var ok bool
			if _, suffix, ok = strings.Cut(suffix, "/"); !ok {
				break
			}
			if candidate := g.imports[suffix]; candidate != nil {
				if _, inModule := g.packagePath(candidate.dir); !inModule {
					p = candidate
					break
				}
			}
		}
	}
	if p != nil && !p.checking {
		return g.check(p), nil
	}
	stub := types.NewPackage(name, path.Base(name))
	stub.MarkComplete()
	return stub, nil
}
