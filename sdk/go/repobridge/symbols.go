package repobridge

import (
	"go/ast"
	"go/parser"
	"go/token"
	"strings"
)

const maxGoBytes = 1 << 20

type fileObservation struct {
	digest   string
	symbols  map[string]string
	unparsed bool
}

func (o Options) autoGo(path string) bool {
	_, explicit := o.Symbols[path]
	return o.AutoSymbols && !explicit && strings.HasSuffix(path, ".go")
}

func observeFile(data []byte, auto bool) fileObservation {
	file := fileObservation{digest: digest(data)}
	if auto {
		file.symbols = goSymbols(data)
		file.unparsed = file.symbols == nil
	}
	return file
}

// A nil inventory rejects the entire file. Never publish a partial parse.
func goSymbols(data []byte) map[string]string {
	if len(data) > maxGoBytes {
		return nil
	}
	fset := token.NewFileSet()
	src, err := parser.ParseFile(fset, "", data, parser.SkipObjectResolution)
	if err != nil {
		return nil
	}
	file := fset.File(src.Pos())
	symbols := make(map[string]string)
	for _, decl := range src.Decls {
		fn, ok := decl.(*ast.FuncDecl)
		if !ok {
			continue
		}
		name := fn.Name.Name
		if fn.Recv != nil {
			if len(fn.Recv.List) != 1 || len(fn.Recv.List[0].Names) > 1 {
				return nil
			}
			base := receiverName(fn.Recv.List[0].Type)
			if base == "" {
				return nil
			}
			name = base + "." + name
		}
		if _, duplicate := symbols[name]; duplicate {
			return nil
		}
		symbols[name] = digest(data[file.Offset(fn.Pos()):file.Offset(fn.End())])
	}
	return symbols
}

// Both T and *T share a method namespace, including generic receivers.
func receiverName(expr ast.Expr) string {
	for {
		switch t := ast.Unparen(expr).(type) {
		case *ast.Ident:
			return t.Name
		case *ast.StarExpr:
			expr = t.X
		case *ast.IndexExpr:
			expr = t.X
		case *ast.IndexListExpr:
			expr = t.X
		default:
			return ""
		}
	}
}
