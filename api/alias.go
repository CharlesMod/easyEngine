package api

import (
	"net/http"
	"path"
	"strings"
)

// An alias listener (serve --alias HOST:PORT=MIND, docs/ENGINE.md section 7m): a second address
// of the same engine on which the model routes mean one named mind. A client that was written
// for one engine and one base URL (a game mod, say) keeps its address, its token and its
// pairing, and is answered by the mind. The gate is the main listener's (the same token store,
// the same scope), judged on the path as it was sent; only after it, a model route is served as
// /minds/MIND/<same path> (the door, a sleeping mind's waking and X-Easy-Priority included),
// for every caller the gate let in. Everything else (the /engine/v1 routes, the setup page) is
// the main listener's own handler.

// AliasHandler is the handler of an alias listener bound to mind. anyHost, tokens and open are
// that listener's own (as AnyHost, Tokens and Open are the main one's); the rest of the API is shared.
func (a *API) AliasHandler(mind string, anyHost bool, tokens Checker, open bool) http.Handler {
	main := a.mux()
	return a.gateFor(listenerPolicy{anyHost: anyHost, tokens: tokens, open: open}, http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		route, ok := aliasRoute(r)
		if !ok {
			main.ServeHTTP(w, r)
			return
		}
		local := localCaller(r)
		if r.Method == http.MethodPost {
			// a body is read as the main route reads it (bounded in silence, time and size), and
			// a caller from another machine has its media refused as there (proxy.go)
			if !local {
				if why := mediaRefusal(r); why != "" {
					clientFail(w, mediaRefused(why))
					return
				}
			}
			give, ok := a.readBody(w, r, local)
			if !ok {
				return
			}
			defer give()
			if !local {
				if why := unscannable(bodyOf(r)); why != "" {
					badRequest(w, why)
					return
				}
				if found, why := mediaIn(bodyOf(r)); found {
					clientFail(w, mediaRefused(why))
					return
				}
				if textOnlyChatPath(route) {
					if why := textOnlyChat(bodyOf(r)); why != "" {
						clientFail(w, mediaRefused(why))
						return
					}
				}
			}
		}
		r.URL.Path, r.URL.RawPath = "/minds/"+mind+route, ""
		a.mindProxy(w, r)
	}))
}

// aliasRoute returns the cleaned path of a request that is a model route (the paired token's
// allow list, scope.go), which an alias serves by its mind.
func aliasRoute(r *http.Request) (string, bool) {
	c := path.Clean("/" + r.URL.Path)
	switch {
	case r.Method == http.MethodPost && proxyPost[c]:
		return c, true
	case r.Method == http.MethodGet && proxyGet[c]:
		return c, true
	}
	return "", false
}

// ParseAlias splits one --alias value, HOST:PORT=MIND.
func ParseAlias(s string) (hostport, mind string, ok bool) {
	i := strings.LastIndex(s, "=")
	if i <= 0 || i == len(s)-1 {
		return "", "", false
	}
	return s[:i], s[i+1:], true
}
