package chud_model

import "core:sync"

// Process-wide "kill" switch for the in-process dashboard: long-running loops (prefill chunks, the
// server's decode loop) check it and bail out, so a model can be unloaded without waiting for the
// request in flight. Never set in plain CLI / --serve use.
@(private = "file") g_abort: bool

request_abort :: proc() {
	sync.atomic_store(&g_abort, true)
}

clear_abort :: proc() {
	sync.atomic_store(&g_abort, false)
}

abort_requested :: proc() -> bool {
	return sync.atomic_load(&g_abort)
}
