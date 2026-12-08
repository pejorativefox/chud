package chud_model

import "core:fmt"
import "core:os"
import "core:strconv"
import "core:strings"
import "core:time"

// Periodic llama.cpp-style progress log while a turn runs (prefill chunks / decode steps).
// Every `interval` it prints one line to stderr with interval + average throughput, MTP acceptance,
// the interval's MoE GPU hit rate / CPU misses / promotions, process CPU% and RAM (anon vs mmap'd).
// Enable by setting m.live.interval > 0 (server default 3 s, `--stats-interval <sec>`).

Live_Phase :: enum {
	Prefill,
	Decode,
}

Live_Stats :: struct {
	interval:   time.Duration, // 0 = disabled
	phase:      Live_Phase,
	total:      int,           // prefill: tokens in this prefill call; decode: max tokens (0 = unknown)
	t_phase:    time.Time,
	t_last:     time.Time,
	last_done:  int,
	moe_last:   MoE_Cache_Stats,
	mtp_last:   MTP_Stats,
	cpu_last:   f64,           // process CPU seconds at t_last
}

live_stats_enabled :: #force_inline proc(m: ^Qwen4_Model) -> bool {
	return m.live.interval > 0
}

// Start a phase. Cheap; safe to call when disabled.
live_stats_begin :: proc(m: ^Qwen4_Model, phase: Live_Phase, total: int) {
	if !live_stats_enabled(m) do return
	ls := &m.live
	now := time.now()
	ls.phase = phase
	ls.total = total
	ls.t_phase = now
	ls.t_last = now
	ls.last_done = 0
	ls.moe_last = m.moe_cache.stats
	ls.mtp_last = m.mtp_stats
	ls.cpu_last = proc_cpu_seconds()
}

// Report progress: `done` = tokens processed (prefill) / generated (decode) in this phase,
// `ctx_pos` = current context position. Prints at most once per interval.
live_stats_tick :: proc(m: ^Qwen4_Model, done: int, ctx_pos: int) {
	if !live_stats_enabled(m) do return
	ls := &m.live
	now := time.now()
	dt := time.duration_seconds(time.diff(ls.t_last, now))
	if dt < time.duration_seconds(ls.interval) do return

	elapsed := time.duration_seconds(time.diff(ls.t_phase, now))
	d_tok := done - ls.last_done
	tps := f64(d_tok) / max(dt, 1e-6)
	avg_tps := f64(done) / max(elapsed, 1e-6)

	b := strings.builder_make(context.temp_allocator)
	switch ls.phase {
	case .Prefill:
		fmt.sbprintf(&b, "[stats] prefill %6.1fs | %d/%d tok (%.0f%%) | %.1f tok/s (avg %.1f)",
			elapsed, done, ls.total, 100.0 * f64(done) / f64(max(ls.total, 1)), tps, avg_tps)
		if avg_tps > 0 && ls.total > done {
			fmt.sbprintf(&b, " | eta %.0fs", f64(ls.total - done) / avg_tps)
		}
	case .Decode:
		fmt.sbprintf(&b, "[stats] decode  %6.1fs | gen %d tok | %.1f tok/s (avg %.1f)", elapsed, done, tps, avg_tps)
		ms := m.mtp_stats
		d_steps := ms.steps - ls.mtp_last.steps
		if d_steps > 0 {
			d_draft := ms.total_drafted - ls.mtp_last.total_drafted
			d_acc := ms.total_accepted - ls.mtp_last.total_accepted
			fmt.sbprintf(&b, " | mtp acc %.0f%% %.2f tok/step",
				100.0 * f64(d_acc) / f64(max(d_draft, 1)), f64(d_acc + d_steps) / f64(d_steps))
		}
	}

	st := m.moe_cache.stats
	d_routed := st.total_routed - ls.moe_last.total_routed
	if d_routed > 0 {
		fmt.sbprintf(&b, " | moe hit %.1f%% fetch %.1f%% cpu-miss %d promo %d rej %d",
			100.0 * f64(st.gpu_hits - ls.moe_last.gpu_hits) / f64(d_routed),
			100.0 * f64(st.fetch_hits - ls.moe_last.fetch_hits) / f64(d_routed),
			st.cpu_misses - ls.moe_last.cpu_misses, st.promotions - ls.moe_last.promotions,
			st.admit_rejects - ls.moe_last.admit_rejects)
	}

	cpu_now := proc_cpu_seconds()
	if cpu_now > 0 && ls.cpu_last > 0 {
		fmt.sbprintf(&b, " | cpu %.0f%%", 100.0 * (cpu_now - ls.cpu_last) / max(dt, 1e-6))
	}
	anon_kib, file_kib := proc_rss_kib()
	if anon_kib > 0 || file_kib > 0 {
		fmt.sbprintf(&b, " | ram %d MiB + %.1f GiB mmap", anon_kib / 1024, f64(file_kib) / (1024.0 * 1024.0))
	}
	fmt.sbprintf(&b, " | ctx %d/%d", ctx_pos, m.max_ctx)
	fmt.eprintln(strings.to_string(b))

	ls.t_last = now
	ls.last_done = done
	ls.moe_last = st
	ls.mtp_last = m.mtp_stats
	ls.cpu_last = cpu_now
}

// utime + stime of this process in seconds (from /proc/self/stat), 0 on failure.
@(private)
proc_cpu_seconds :: proc() -> f64 {
	data, err := os.read_entire_file("/proc/self/stat", context.temp_allocator)
	if err != nil do return 0
	s := string(data)
	rp := strings.last_index_byte(s, ')')
	if rp < 0 do return 0
	// Fields after ")": state(3) ppid(4) ... utime(14) stime(15) -> indices 11, 12
	fields := strings.fields(s[rp + 1:], context.temp_allocator)
	if len(fields) < 13 do return 0
	ut, ok1 := strconv.parse_u64(fields[11])
	stt, ok2 := strconv.parse_u64(fields[12])
	if !ok1 || !ok2 do return 0
	CLK_TCK :: 100.0 // USER_HZ on Linux
	return f64(ut + stt) / CLK_TCK
}

// RssAnon / RssFile of this process in KiB (from /proc/self/status).
@(private)
proc_rss_kib :: proc() -> (anon, file: int) {
	data, err := os.read_entire_file("/proc/self/status", context.temp_allocator)
	if err != nil do return
	it := string(data)
	for line in strings.split_lines_iterator(&it) {
		is_anon := strings.has_prefix(line, "RssAnon:")
		is_file := strings.has_prefix(line, "RssFile:")
		if !is_anon && !is_file do continue
		f := strings.fields(line, context.temp_allocator)
		if len(f) < 2 do continue
		v, _ := strconv.parse_int(f[1])
		if is_anon {
			anon = v
		} else {
			file = v
		}
	}
	return
}
