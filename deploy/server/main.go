// Static HTTP server for the public STCQuant site.
package main

import (
	"log"
	"net/http"
	"os"
	"path/filepath"
	"strings"
)

var siteDir string

func handleStatic(w http.ResponseWriter, r *http.Request) {
	w.Header().Set("X-Content-Type-Options", "nosniff")
	ext := strings.ToLower(filepath.Ext(r.URL.Path))
	switch {
	case ext == ".html" || r.URL.Path == "/" || strings.HasSuffix(r.URL.Path, "/"):
		w.Header().Set("Cache-Control", "public, max-age=60, must-revalidate")
	default:
		w.Header().Set("Cache-Control", "public, max-age=3600")
	}
	path := filepath.Join(siteDir, filepath.FromSlash(strings.TrimPrefix(r.URL.Path, "/")))
	if path != siteDir && !strings.HasPrefix(path, siteDir+string(filepath.Separator)) {
		http.NotFound(w, r)
		return
	}
	f, err := os.Open(path)
	if err == nil {
		if fi, serr := f.Stat(); serr == nil && fi.IsDir() {
			_ = f.Close()
			f, err = os.Open(filepath.Join(path, "index.html"))
		}
	}
	if err != nil {
		http.NotFound(w, r)
		return
	}
	defer func() { _ = f.Close() }()
	fi, err := f.Stat()
	if err != nil || fi.IsDir() {
		http.NotFound(w, r)
		return
	}
	http.ServeContent(w, r, fi.Name(), fi.ModTime(), f)
}

func main() {
	siteDir = os.Getenv("SITE_DIR")
	if siteDir == "" {
		siteDir = "/srv/site"
	}
	port := os.Getenv("PORT")
	if port == "" {
		port = "8080"
	}

	mux := http.NewServeMux()
	mux.HandleFunc("/healthz", func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Cache-Control", "no-store")
		_, _ = w.Write([]byte("ok\n"))
	})
	mux.HandleFunc("/", handleStatic)

	log.Printf("listening on :%s serving %s", port, siteDir)
	log.Fatal(http.ListenAndServe(":"+port, mux))
}
