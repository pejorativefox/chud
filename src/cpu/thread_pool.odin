package chud_cpu

import "core:sync"
import "core:thread"

Parallel_Fn :: #type proc(ctx: rawptr, start, end: int)

Thread_Pool :: struct {
	num_threads: int,
	workers:     []^thread.Thread,
	mutex:       sync.Mutex,
	cv_work:     sync.Cond,
	cv_done:     sync.Cond,

	// Current batch state (protected by atomic generation + mutex for sleep/wake)
	job_fn:      Parallel_Fn,
	job_ctx:     rawptr,
	total_items: int,
	chunk_size:  int,
	next_item:   int, // atomic
	active_left: int, // atomic
	generation:  u64, // atomic
	shutdown:    bool,
}

@(private)
Worker_Arg :: struct {
	pool: ^Thread_Pool,
	id:   int,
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
		// Brief spin-wait for low-latency MoE token decode wakeups
		spun := false
		for _ in 0 ..< 2048 {
			if sync.atomic_load(&p.generation) != my_gen {
				spun = true
				break
			}
			sync.cpu_relax()
		}
		if !spun {
			sync.mutex_lock(&p.mutex)
			for sync.atomic_load(&p.generation) == my_gen && !p.shutdown {
				sync.cond_wait(&p.cv_work, &p.mutex)
			}
			shut := p.shutdown
			sync.mutex_unlock(&p.mutex)
			if shut do return
		}
		if sync.atomic_load(&p.shutdown) do return

		my_gen = sync.atomic_load(&p.generation)
		run_work_loop(p)

		if sync.atomic_sub(&p.active_left, 1) == 1 {
			sync.mutex_lock(&p.mutex)
			sync.cond_signal(&p.cv_done)
			sync.mutex_unlock(&p.mutex)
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

	// Publish new generation and wake sleeping workers
	sync.mutex_lock(&p.mutex)
	sync.atomic_add(&p.generation, 1)
	sync.cond_broadcast(&p.cv_work)
	sync.mutex_unlock(&p.mutex)

	// Main thread participates immediately
	run_work_loop(p)

	// Wait for workers to finish
	for sync.atomic_load(&p.active_left) > 0 {
		for _ in 0 ..< 1024 {
			if sync.atomic_load(&p.active_left) == 0 do return
			sync.cpu_relax()
		}
		sync.mutex_lock(&p.mutex)
		for sync.atomic_load(&p.active_left) > 0 {
			sync.cond_wait(&p.cv_done, &p.mutex)
		}
		sync.mutex_unlock(&p.mutex)
	}
}
