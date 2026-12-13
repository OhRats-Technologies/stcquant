// Simple password-gated static server for the STCQuant site.
//
// The password comes from the SITE_PASSWORD environment variable (set in
// Coolify, never committed). A correct login sets a per-process session
// cookie; all other routes require it. The session token is random at
// startup, so redeploys invalidate existing logins.
package main

import (
	"crypto/rand"
	"crypto/subtle"
	"encoding/hex"
	"html/template"
	"log"
	"net/http"
	"os"
	"path/filepath"
	"strings"
	"time"
)

const cookieName = "stcquant_session"

var (
	password string
	token    string
	siteDir  string
)

var loginPage = template.Must(template.New("login").Parse(`<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>STCQuant</title>
<style>
  body { margin:0; min-height:100vh; display:grid; place-items:center; background:#0a0a0c; color:#e8e6df; font-family:ui-serif, Georgia, serif; }
  main { text-align:center; padding:2rem; }
  h1 { font-weight:400; font-size:2.5rem; letter-spacing:.02em; margin:0 0 .5rem; }
  p.sub { color:#9a978c; margin:0 0 2rem; font-style:italic; }
  form { display:flex; gap:.5rem; justify-content:center; }
  input { background:#151518; border:1px solid #33322e; color:#e8e6df; padding:.6rem .9rem; border-radius:.375rem; font-size:1rem; width:16rem; }
  button { background:#e8e6df; color:#0a0a0c; border:0; padding:.6rem 1.2rem; border-radius:.375rem; font-size:1rem; cursor:pointer; }
  .err { color:#e0655f; margin-top:1rem; min-height:1.2em; }
</style>
</head>
<body>
<main>
  <h1>STCQuant</h1>
  <p class="sub">exact quantization with spherical tail-biting trellis codes</p>
  <form method="post" action="/login">
    <input type="hidden" name="next" value="{{.Next}}">
    <input type="password" name="password" placeholder="Password" autocomplete="current-password" autofocus required>
    <button type="submit">Enter</button>
  </form>
  {{if .Error}}<div class="err">Incorrect password.</div>{{end}}
</main>
</body>
</html>`))

func authed(r *http.Request) bool {
	c, err := r.Cookie(cookieName)
	if err != nil {
		return false
	}
	return subtle.ConstantTimeCompare([]byte(c.Value), []byte(token)) == 1
}

func safeNext(next string) string {
	if strings.HasPrefix(next, "/") && !strings.HasPrefix(next, "//") {
		return next
	}
	return "/"
}

func secure(r *http.Request) bool {
	return r.TLS != nil || r.Header.Get("X-Forwarded-Proto") == "https"
}

func handleLogin(w http.ResponseWriter, r *http.Request) {
	w.Header().Set("Cache-Control", "no-store")
	w.Header().Set("X-Content-Type-Options", "nosniff")
	w.Header().Set("Referrer-Policy", "no-referrer")
	if authed(r) {
		http.Redirect(w, r, safeNext(r.URL.Query().Get("next")), http.StatusSeeOther)
		return
	}
	next := safeNext(r.FormValue("next"))
	if r.Method != http.MethodPost {
		_ = loginPage.Execute(w, map[string]any{"Next": next})
		return
	}
	got := r.FormValue("password")
	if subtle.ConstantTimeCompare([]byte(got), []byte(password)) == 1 {
		http.SetCookie(w, &http.Cookie{
			Name:     cookieName,
			Value:    token,
			Path:     "/",
			MaxAge:   int((30 * 24 * time.Hour).Seconds()),
			HttpOnly: true,
			Secure:   secure(r),
			SameSite: http.SameSiteLaxMode,
		})
		http.Redirect(w, r, next, http.StatusSeeOther)
		return
	}
	time.Sleep(500 * time.Millisecond)
	w.WriteHeader(http.StatusUnauthorized)
	_ = loginPage.Execute(w, map[string]any{"Next": next, "Error": true})
}

func handleStatic(w http.ResponseWriter, r *http.Request) {
	w.Header().Set("X-Content-Type-Options", "nosniff")
	ext := strings.ToLower(filepath.Ext(r.URL.Path))
	switch {
	case ext == ".html" || r.URL.Path == "/":
		w.Header().Set("Cache-Control", "no-store")
	default:
		w.Header().Set("Cache-Control", "private, max-age=3600")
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
	password = os.Getenv("SITE_PASSWORD")
	if password == "" {
		log.Fatal("SITE_PASSWORD is required")
	}
	siteDir = os.Getenv("SITE_DIR")
	if siteDir == "" {
		siteDir = "/srv/site"
	}
	port := os.Getenv("PORT")
	if port == "" {
		port = "8080"
	}
	raw := make([]byte, 32)
	if _, err := rand.Read(raw); err != nil {
		log.Fatal(err)
	}
	token = hex.EncodeToString(raw)

	mux := http.NewServeMux()
	mux.HandleFunc("/healthz", func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Cache-Control", "no-store")
		_, _ = w.Write([]byte("ok\n"))
	})
	mux.HandleFunc("/login", handleLogin)
	mux.HandleFunc("/logout", func(w http.ResponseWriter, r *http.Request) {
		http.SetCookie(w, &http.Cookie{Name: cookieName, Value: "", Path: "/", MaxAge: -1, HttpOnly: true, Secure: secure(r), SameSite: http.SameSiteLaxMode})
		http.Redirect(w, r, "/login", http.StatusSeeOther)
	})
	mux.HandleFunc("/", func(w http.ResponseWriter, r *http.Request) {
		if !authed(r) {
			target := "/login?next=" + safeNext(r.URL.Path)
			http.Redirect(w, r, target, http.StatusSeeOther)
			return
		}
		handleStatic(w, r)
	})

	log.Printf("listening on :%s serving %s", port, siteDir)
	log.Fatal(http.ListenAndServe(":"+port, mux))
}
