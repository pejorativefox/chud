package chud_cpu

import "core:sync"
import "core:thread"

Parallel_Fn :: #type proc(ctx: rawptr, start, end: int)

Thread_Pool :: struct {
	num_threads:  int,
	workers:      []^thread.Thread,
	mutex:        sync.Mutex,
	cv_work:      sync.Cond,
	cv_done:      sync.Cond,

	// Current batch state (lock-free fast path during active decode; mutex+cond fallback when idle)
	job_fn:       Parallel_Fn,
	job_ctx:      rawptr,
	total_items:  int,
	chunk_size:   int,
	next_item:    int, // atomic
	active_left:  int, // atomic
	sleepers:     int, // atomic: workers currently sleeping or entering sleep under mutex
	main_waiting: int, // atomic: main thread sleeping in cv_done
	generation:   u64, // atomic
	shutdown:     bool,
}

@(private)
run_work_loop :: proc(p: ^Thread_Pool) {
	fn := p.job_fn
	ctx := p.job_ctx
	total := p.total_items
	chunk := p.chunk_size
	for {
		start := sync.atomic_add(&p.next_item, chunk)
		if start >= total do break
		end := min(start + chunk, total)
		fn(ctx, start, end)
	}
}

@(private)
worker_main :: proc(t: ^thread.Thread) {
	p := cast(^Thread_Pool)t.data
	my_gen: u64 = 0

	for {
		// Spin-wait ~1-2 ms so workers stay hot across consecutive layers with zero futex latency,
		// then park cleanly on cv_work when idle between requests.
		spun := false
		for _ in 0 ..< 65536 {
			if sync.atomic_load(&p.generation) != my_gen {
				spun = true
				break
			}
			sync.cpu_relax()
		}
		if !spun {
			sync.mutex_lock(&p.mutex)
			sync.atomic_add(&p.sleepers, 1)
			for sync.atomic_load(&p.generation) == my_gen && !p.shutdown {
				sync.cond_wait(&p.cv_work, &p.mutex)
			}
			sync.atomic_sub(&p.sleepers, 1)
			shut := p.shutdown
			sync.mutex_unlock(&p.mutex)
			if shut do return
		}
		if sync.atomic_load(&p.shutdown) do return

		my_gen = sync.atomic_load(&p.generation)
		run_work_loop(p)

		if sync.atomic_sub(&p.active_left, 1) == 1 {
			if sync.atomic_load(&p.main_waiting) != 0 {
				sync.mutex_lock(&p.mutex)
				sync.cond_signal(&p.cv_done)
				sync.mutex_unlock(&p.mutex)
			}
		}
	}
}

pool_init :: proc(num_threads: int) -> ^Thread_Pool {
	n := max(num_threads, 1)
	p := new(Thread_Pool)
	p.num_threads = n
	if n > 1 {
		p.workers = make([]^thread.Thread, n - 1)
		for i in 0 ..< n - 1 {
			t := thread.create(worker_main)
			t.data = p
			p.workers[i] = t
			thread.start(t)
		}
	}
	return p
}

pool_destroy :: proc(p: ^Thread_Pool) {
	if p == nil do return
	if len(p.workers) > 0 {
		sync.mutex_lock(&p.mutex)
		sync.atomic_store(&p.shutdown, true)
		sync.atomic_add(&p.generation, 1)
		sync.cond_broadcast(&p.cv_work)
		sync.mutex_unlock(&p.mutex)

		for t in p.workers {
			thread.join(t)
			thread.destroy(t)
		}
		delete(p.workers)
	}
	free(p)
}

parallel_for :: proc(p: ^Thread_Pool, n_items: int, ctx: rawptr, fn: Parallel_Fn, min_chunk := 16) {
	if n_items <= 0 do return
	if p == nil || p.num_threads <= 1 || n_items <= min_chunk {
		fn(ctx, 0, n_items)
		return
	}

	chunk := max(min_chunk, n_items / (p.num_threads * 4))
	p.job_fn = fn
	p.job_ctx = ctx
	p.total_items = n_items
	p.chunk_size = chunk
	sync.atomic_store(&p.next_item, 0)
	sync.atomic_store(&p.active_left, p.num_threads - 1)

	// Publish new generation; only take mutex/futex if at least one worker parked.
	sync.atomic_add(&p.generation, 1)
	if sync.atomic_load(&p.sleepers) > 0 {
		sync.mutex_lock(&p.mutex)
		sync.cond_broadcast(&p.cv_work)
		sync.mutex_unlock(&p.mutex)
	}

	// Main thread participates immediately
	run_work_loop(p)

	// Spin briefly for workers to finish before parking on cv_done
	for sync.atomic_load(&p.active_left) > 0 {
		for _ in 0 ..< 4096 {
			if sync.atomic_load(&p.active_left) == 0 do return
			sync.cpu_relax()
		}
		sync.mutex_lock(&p.mutex)
		sync.atomic_store(&p.main_waiting, 1)
		for sync.atomic_load(&p.active_left) > 0 {
			sync.cond_wait(&p.cv_done, &p.mutex)
		}
		sync.atomic_store(&p.main_waiting, 0)
		sync.mutex_unlock(&p.mutex)
	}
}
