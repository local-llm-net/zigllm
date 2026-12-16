// CPU Threading and NUMA Optimization
// Advanced parallel computation support for transformer inference
//
// Key features:
// 1. Thread pool management for parallel operations
// 2. NUMA-aware memory allocation and computation
// 3. Work-stealing scheduling for load balancing
// 4. CPU topology detection and optimization
// 5. Parallel matrix operations and attention computation

const std = @import("std");
const Tensor = @import("tensor.zig").Tensor;

// Thread Pool Configuration
pub const ThreadPoolConfig = struct {
    num_threads: u32,
    numa_policy: NumaPolicy = .balanced,
    work_stealing: bool = true,
    affinity_enabled: bool = true,
    stack_size: usize = 2 * 1024 * 1024, // 2MB per thread

    pub fn detect() ThreadPoolConfig {
        const cpu_count = @as(u32, @intCast(std.Thread.getCpuCount() catch 4));
        return ThreadPoolConfig{
            .num_threads = @max(1, cpu_count - 1), // Leave one core for OS
        };
    }
};

// NUMA Memory Policy
pub const NumaPolicy = enum {
    local, // Prefer local NUMA node
    interleave, // Interleave across all NUMA nodes
    balanced, // Automatic balancing
    disabled, // No NUMA awareness

    pub fn fromString(str: []const u8) NumaPolicy {
        if (std.mem.eql(u8, str, "local")) return .local;
        if (std.mem.eql(u8, str, "interleave")) return .interleave;
        if (std.mem.eql(u8, str, "balanced")) return .balanced;
        return .disabled;
    }
};

// CPU Topology Information
pub const CpuTopology = struct {
    num_cores: u32,
    num_threads: u32,
    num_numa_nodes: u32,
    cache_line_size: u32,
    l1_cache_size: u64,
    l2_cache_size: u64,
    l3_cache_size: u64,

    pub fn detect() CpuTopology {
        // Simplified detection - in production, would query /proc/cpuinfo, CPUID, etc.
        const cpu_count = @as(u32, @intCast(std.Thread.getCpuCount() catch 4));

        return CpuTopology{
            .num_cores = cpu_count,
            .num_threads = cpu_count, // Assuming no hyperthreading for simplicity
            .num_numa_nodes = @max(1, cpu_count / 8), // Rough estimate
            .cache_line_size = 64,
            .l1_cache_size = 32 * 1024, // 32KB
            .l2_cache_size = 256 * 1024, // 256KB
            .l3_cache_size = 8 * 1024 * 1024, // 8MB
        };
    }

    pub fn print(self: CpuTopology) void {
        std.debug.print("=== CPU Topology ===\n", .{});
        std.debug.print("Cores: {}\n", .{self.num_cores});
        std.debug.print("Threads: {}\n", .{self.num_threads});
        std.debug.print("NUMA Nodes: {}\n", .{self.num_numa_nodes});
        std.debug.print("Cache Line Size: {} bytes\n", .{self.cache_line_size});
        std.debug.print("L1 Cache: {} KB\n", .{self.l1_cache_size / 1024});
        std.debug.print("L2 Cache: {} KB\n", .{self.l2_cache_size / 1024});
        std.debug.print("L3 Cache: {} KB\n", .{self.l3_cache_size / 1024});
        std.debug.print("====================\n", .{});
    }
};

// Work Item for Thread Pool
pub const WorkItem = struct {
    func: *const fn (*WorkItem) void,
    data: ?*anyopaque = null,
    completed: std.atomic.Value(bool) = std.atomic.Value(bool).init(false),

    pub fn execute(self: *WorkItem) void {
        self.func(self);
        self.completed.store(true, .release);
    }

    pub fn isCompleted(self: *const WorkItem) bool {
        return self.completed.load(.acquire);
    }

    pub fn waitForCompletion(self: *const WorkItem) void {
        while (!self.isCompleted()) {
            std.Thread.yield() catch {};
        }
    }
};

// Work-Stealing Queue
//
// Each worker owns one queue. The owner pushes and pops at the tail (LIFO,
// good cache locality); idle workers steal from the head (FIFO, oldest work).
//
// Educational note: production work-stealing deques (Chase-Lev) are lock-free
// and rely on carefully ordered atomics. Here a mutex guards the ring buffer:
// the push/pop/steal semantics are the same, but the code is easy to verify
// and free of data races, which matters more in a teaching codebase.
pub const WorkStealingQueue = struct {
    items: []?*WorkItem,
    head: u32,
    tail: u32,
    capacity: u32,
    mutex: std.Thread.Mutex = .{},
    allocator: std.mem.Allocator,

    pub fn init(allocator: std.mem.Allocator, capacity: u32) !WorkStealingQueue {
        const items = try allocator.alloc(?*WorkItem, capacity);
        @memset(items, null);

        return WorkStealingQueue{
            .items = items,
            .head = 0,
            .tail = 0,
            .capacity = capacity,
            .allocator = allocator,
        };
    }

    pub fn deinit(self: *WorkStealingQueue) void {
        self.allocator.free(self.items);
    }

    /// Push work at the tail. Returns false if the queue is full.
    pub fn push(self: *WorkStealingQueue, item: *WorkItem) bool {
        self.mutex.lock();
        defer self.mutex.unlock();

        const next_tail = (self.tail + 1) % self.capacity;
        if (next_tail == self.head) {
            return false; // Queue full (one slot is kept empty)
        }

        self.items[self.tail] = item;
        self.tail = next_tail;
        return true;
    }

    /// Owner side: take the most recently pushed item (LIFO).
    pub fn pop(self: *WorkStealingQueue) ?*WorkItem {
        self.mutex.lock();
        defer self.mutex.unlock();

        if (self.tail == self.head) {
            return null; // Queue empty
        }

        const prev_tail = if (self.tail == 0) self.capacity - 1 else self.tail - 1;
        const item = self.items[prev_tail];
        self.items[prev_tail] = null;
        self.tail = prev_tail;
        return item;
    }

    /// Thief side: take the oldest item (FIFO).
    pub fn steal(self: *WorkStealingQueue) ?*WorkItem {
        self.mutex.lock();
        defer self.mutex.unlock();

        if (self.head == self.tail) {
            return null; // Queue empty
        }

        const item = self.items[self.head];
        self.items[self.head] = null;
        self.head = (self.head + 1) % self.capacity;
        return item;
    }

    pub fn size(self: *WorkStealingQueue) u32 {
        self.mutex.lock();
        defer self.mutex.unlock();
        return if (self.tail >= self.head) self.tail - self.head else self.capacity - self.head + self.tail;
    }
};

// Thread Pool Worker
pub const Worker = struct {
    id: u32,
    thread: std.Thread,
    queue: WorkStealingQueue,
    pool: *ThreadPool,
    should_stop: std.atomic.Value(bool),

    pub fn init(allocator: std.mem.Allocator, id: u32, pool: *ThreadPool) !Worker {
        return Worker{
            .id = id,
            .thread = undefined,
            .queue = try WorkStealingQueue.init(allocator, 256),
            .pool = pool,
            .should_stop = std.atomic.Value(bool).init(false),
        };
    }

    pub fn deinit(self: *Worker) void {
        self.queue.deinit();
    }

    pub fn start(self: *Worker) !void {
        self.thread = try std.Thread.spawn(.{}, workerLoop, .{self});
    }

    pub fn stop(self: *Worker) void {
        self.should_stop.store(true, .release);
        self.thread.join();
    }

    fn workerLoop(self: *Worker) void {
        while (!self.should_stop.load(.acquire)) {
            // Try to get work from own queue first
            var work_item = self.queue.pop();

            // If no work, try to steal from other workers
            if (work_item == null) {
                work_item = self.stealWork();
            }

            if (work_item) |item| {
                item.execute();
            } else {
                // No work available, yield to OS
                std.Thread.yield() catch {};
            }
        }
    }

    fn stealWork(self: *Worker) ?*WorkItem {
        // Try to steal work from other workers in round-robin fashion
        for (0..self.pool.workers.len) |i| {
            const target_id = (self.id + 1 + i) % @as(u32, @intCast(self.pool.workers.len));
            if (target_id == self.id) continue;

            if (self.pool.workers[target_id].queue.steal()) |item| {
                return item;
            }
        }
        return null;
    }
};

// Main Thread Pool
pub const ThreadPool = struct {
    workers: []Worker,
    config: ThreadPoolConfig,
    topology: CpuTopology,
    allocator: std.mem.Allocator,
    next_worker: std.atomic.Value(u32),
    running: bool = false,

    /// Create the pool and its worker queues. Threads are not started until
    /// `start` is called, so work can be queued (and inspected) beforehand.
    pub fn init(allocator: std.mem.Allocator, config: ThreadPoolConfig) !ThreadPool {
        const topology = CpuTopology.detect();

        const workers = try allocator.alloc(Worker, config.num_threads);
        errdefer allocator.free(workers);

        const pool = ThreadPool{
            .workers = workers,
            .config = config,
            .topology = topology,
            .allocator = allocator,
            .next_worker = std.atomic.Value(u32).init(0),
        };

        // Initialize workers. Each worker's back-pointer to the pool is set in
        // `start`, once the pool has reached its final address (returning
        // `pool` by value here would leave a pointer to this stack frame).
        var initialized: usize = 0;
        errdefer for (workers[0..initialized]) |*worker| worker.deinit();
        for (workers, 0..) |*worker, i| {
            worker.* = try Worker.init(allocator, @intCast(i), undefined);
            initialized += 1;
        }

        return pool;
    }

    pub fn deinit(self: *ThreadPool) void {
        self.stop();
        for (self.workers) |*worker| {
            worker.deinit();
        }
        self.allocator.free(self.workers);
    }

    pub fn start(self: *ThreadPool) !void {
        if (self.running) return;
        for (self.workers) |*worker| {
            worker.pool = self;
            worker.should_stop.store(false, .release);
        }
        for (self.workers, 0..) |*worker, i| {
            worker.start() catch |err| {
                // Stop the workers that did start before reporting the error
                for (self.workers[0..i]) |*started| started.stop();
                return err;
            };
        }
        self.running = true;

        std.debug.print("Thread pool started with {} workers\n", .{self.workers.len});
        if (self.config.numa_policy != .disabled) {
            std.debug.print("NUMA policy: {s}\n", .{@tagName(self.config.numa_policy)});
        }
    }

    /// Stop and join all worker threads. Safe to call more than once, and on
    /// a pool that was never started.
    pub fn stop(self: *ThreadPool) void {
        if (!self.running) return;
        for (self.workers) |*worker| {
            worker.stop();
        }
        self.running = false;
        std.debug.print("Thread pool stopped\n", .{});
    }

    pub fn submit(self: *ThreadPool, work_item: *WorkItem) bool {
        // Round-robin assignment to worker queues
        const worker_id = self.next_worker.fetchAdd(1, .acq_rel) % @as(u32, @intCast(self.workers.len));
        return self.workers[worker_id].queue.push(work_item);
    }

    pub fn submitToWorker(self: *ThreadPool, worker_id: u32, work_item: *WorkItem) bool {
        if (worker_id >= self.workers.len) return false;
        return self.workers[worker_id].queue.push(work_item);
    }

    pub fn getWorkerCount(self: *const ThreadPool) u32 {
        return @intCast(self.workers.len);
    }

    /// Caller owns the returned slice (allocated with the pool's allocator).
    pub fn getQueueSizes(self: *const ThreadPool) []u32 {
        var sizes = self.allocator.alloc(u32, self.workers.len) catch return &[_]u32{};
        for (self.workers, 0..) |*worker, i| {
            sizes[i] = worker.queue.size();
        }
        return sizes;
    }
};

// Parallel Matrix Operations
pub const ParallelOps = struct {
    thread_pool: *ThreadPool,

    pub fn init(thread_pool: *ThreadPool) ParallelOps {
        return ParallelOps{ .thread_pool = thread_pool };
    }

    // Parallel Matrix Multiplication Context
    const MatMulContext = struct {
        a: *const Tensor(f32),
        b: *const Tensor(f32),
        c: *Tensor(f32),
        start_row: u32,
        end_row: u32,
        allocator: std.mem.Allocator,

        fn execute(work_item: *WorkItem) void {
            const ctx = @as(*MatMulContext, @ptrCast(@alignCast(work_item.data.?)));

            // Perform matrix multiplication for assigned rows
            for (ctx.start_row..ctx.end_row) |i| {
                for (0..ctx.c.shape[1]) |j| {
                    var sum: f32 = 0.0;
                    for (0..ctx.a.shape[1]) |k| {
                        const a_val = ctx.a.get(&[_]usize{ i, k }) catch 0.0;
                        const b_val = ctx.b.get(&[_]usize{ k, j }) catch 0.0;
                        sum += a_val * b_val;
                    }
                    ctx.c.set(&[_]usize{ i, j }, sum) catch {};
                }
            }
        }
    };

    pub fn matmul(self: *ParallelOps, a: *const Tensor(f32), b: *const Tensor(f32), c: *Tensor(f32)) !void {
        const num_workers: usize = self.thread_pool.getWorkerCount();
        const rows: usize = c.shape[0];

        const contexts = try self.thread_pool.allocator.alloc(MatMulContext, num_workers);
        defer self.thread_pool.allocator.free(contexts);

        const work_items = try self.thread_pool.allocator.alloc(WorkItem, num_workers);
        defer self.thread_pool.allocator.free(work_items);

        // Create work items
        for (0..num_workers) |i| {
            // Split rows as evenly as possible; the first `rows % num_workers`
            // chunks get one extra row, so every row is covered.
            const start_row: u32 = @intCast(i * rows / num_workers);
            const end_row: u32 = @intCast((i + 1) * rows / num_workers);

            contexts[i] = MatMulContext{
                .a = a,
                .b = b,
                .c = c,
                .start_row = start_row,
                .end_row = end_row,
                .allocator = self.thread_pool.allocator,
            };

            work_items[i] = WorkItem{
                .func = MatMulContext.execute,
                .data = &contexts[i],
            };

            // If the worker's queue is full, run the chunk on this thread
            if (!self.thread_pool.submit(&work_items[i])) work_items[i].execute();
        }

        // Wait for all work to complete
        for (work_items) |*item| {
            item.waitForCompletion();
        }
    }

    // Parallel Softmax Context
    const SoftmaxContext = struct {
        input: *const Tensor(f32),
        output: *Tensor(f32),
        start_row: u32,
        end_row: u32,

        fn execute(work_item: *WorkItem) void {
            const ctx = @as(*SoftmaxContext, @ptrCast(@alignCast(work_item.data.?)));

            for (ctx.start_row..ctx.end_row) |i| {
                // Find maximum for numerical stability
                var max_val: f32 = -std.math.inf(f32);
                for (0..ctx.input.shape[1]) |j| {
                    const val = ctx.input.get(&[_]usize{ i, j }) catch 0.0;
                    max_val = @max(max_val, val);
                }

                // Compute exponentials and sum
                var sum: f32 = 0.0;
                for (0..ctx.input.shape[1]) |j| {
                    const val = ctx.input.get(&[_]usize{ i, j }) catch 0.0;
                    const exp_val = @exp(val - max_val);
                    ctx.output.set(&[_]usize{ i, j }, exp_val) catch {};
                    sum += exp_val;
                }

                // Normalize
                for (0..ctx.output.shape[1]) |j| {
                    const val = ctx.output.get(&[_]usize{ i, j }) catch 0.0;
                    ctx.output.set(&[_]usize{ i, j }, val / sum) catch {};
                }
            }
        }
    };

    pub fn softmax(self: *ParallelOps, input: *const Tensor(f32), output: *Tensor(f32), axis: u32) !void {
        if (axis != 1) {
            return error.UnsupportedAxis; // Only support row-wise softmax for now
        }

        const num_workers: usize = self.thread_pool.getWorkerCount();
        const rows: usize = input.shape[0];

        const contexts = try self.thread_pool.allocator.alloc(SoftmaxContext, num_workers);
        defer self.thread_pool.allocator.free(contexts);

        const work_items = try self.thread_pool.allocator.alloc(WorkItem, num_workers);
        defer self.thread_pool.allocator.free(work_items);

        for (0..num_workers) |i| {
            // Split rows as evenly as possible; the first `rows % num_workers`
            // chunks get one extra row, so every row is covered.
            const start_row: u32 = @intCast(i * rows / num_workers);
            const end_row: u32 = @intCast((i + 1) * rows / num_workers);

            contexts[i] = SoftmaxContext{
                .input = input,
                .output = output,
                .start_row = start_row,
                .end_row = end_row,
            };

            work_items[i] = WorkItem{
                .func = SoftmaxContext.execute,
                .data = &contexts[i],
            };

            // If the worker's queue is full, run the chunk on this thread
            if (!self.thread_pool.submit(&work_items[i])) work_items[i].execute();
        }

        for (work_items) |*item| {
            item.waitForCompletion();
        }
    }
};

// NUMA-Aware Memory Allocator
pub const NumaAllocator = struct {
    base_allocator: std.mem.Allocator,
    numa_policy: NumaPolicy,
    topology: CpuTopology,

    pub fn init(base_allocator: std.mem.Allocator, numa_policy: NumaPolicy) NumaAllocator {
        return NumaAllocator{
            .base_allocator = base_allocator,
            .numa_policy = numa_policy,
            .topology = CpuTopology.detect(),
        };
    }

    pub fn allocator(self: *NumaAllocator) std.mem.Allocator {
        return std.mem.Allocator{
            .ptr = self,
            .vtable = &.{
                .alloc = allocFn,
                .resize = resizeFn,
                .remap = remapFn,
                .free = freeFn,
            },
        };
    }

    fn allocFn(ctx: *anyopaque, len: usize, alignment: std.mem.Alignment, ra: usize) ?[*]u8 {
        const self = @as(*NumaAllocator, @ptrCast(@alignCast(ctx)));

        // For now, just delegate to base allocator
        // In production, would use numa_alloc_local(), numa_alloc_interleaved(), etc.
        return self.base_allocator.rawAlloc(len, alignment, ra);
    }

    fn resizeFn(ctx: *anyopaque, buf: []u8, alignment: std.mem.Alignment, new_len: usize, ra: usize) bool {
        const self = @as(*NumaAllocator, @ptrCast(@alignCast(ctx)));
        return self.base_allocator.rawResize(buf, alignment, new_len, ra);
    }

    fn remapFn(ctx: *anyopaque, buf: []u8, alignment: std.mem.Alignment, new_len: usize, ra: usize) ?[*]u8 {
        const self = @as(*NumaAllocator, @ptrCast(@alignCast(ctx)));
        return self.base_allocator.rawRemap(buf, alignment, new_len, ra);
    }

    fn freeFn(ctx: *anyopaque, buf: []u8, alignment: std.mem.Alignment, ra: usize) void {
        const self = @as(*NumaAllocator, @ptrCast(@alignCast(ctx)));
        self.base_allocator.rawFree(buf, alignment, ra);
    }

    pub fn getPreferredNode(self: *NumaAllocator, thread_id: u32) u32 {
        return switch (self.numa_policy) {
            .local => thread_id % self.topology.num_numa_nodes,
            .interleave => thread_id % self.topology.num_numa_nodes,
            .balanced => thread_id % self.topology.num_numa_nodes,
            .disabled => 0,
        };
    }
};

// Threading Utilities
pub const ThreadingUtils = struct {
    pub fn setThreadAffinity(thread_id: u32, core_id: u32) !void {
        // Platform-specific thread affinity setting
        // On Linux: pthread_setaffinity_np()
        // On Windows: SetThreadAffinityMask()
        // For now, this is a stub
        _ = thread_id;
        _ = core_id;
    }

    pub fn getCurrentThreadId() std.Thread.Id {
        return std.Thread.getCurrentId();
    }

    pub fn yield() void {
        std.Thread.yield() catch {};
    }

    pub fn sleep(ms: u64) void {
        std.Thread.sleep(ms * std.time.ns_per_ms);
    }

    /// Typical cache line size on modern x86_64 and ARM64 CPUs. (Apple M-series
    /// cores use 128-byte lines for some caches; 64 is still a safe alignment
    /// for avoiding false sharing between adjacent small objects.)
    pub const cache_line_size = 64;

    pub fn getCacheLineSize() u32 {
        return cache_line_size;
    }

    /// Cache-line-aligned allocation. Free the result with `allocator.free`.
    ///
    /// Aligning hot per-thread data to cache lines avoids "false sharing", where
    /// two threads write different variables that happen to share a line and
    /// the line ping-pongs between cores.
    pub fn allocAligned(allocator: std.mem.Allocator, comptime T: type, count: usize) ![]align(@max(@alignOf(T), cache_line_size)) T {
        return allocator.alignedAlloc(T, .fromByteUnits(@max(@alignOf(T), cache_line_size)), count);
    }
};

// Performance Monitoring
pub const ThreadPoolStats = struct {
    total_tasks_executed: std.atomic.Value(u64),
    total_work_stolen: std.atomic.Value(u64),
    average_queue_depth: f64,
    cpu_utilization: f64,

    pub fn init() ThreadPoolStats {
        return ThreadPoolStats{
            .total_tasks_executed = std.atomic.Value(u64).init(0),
            .total_work_stolen = std.atomic.Value(u64).init(0),
            .average_queue_depth = 0.0,
            .cpu_utilization = 0.0,
        };
    }

    pub fn recordTaskExecution(self: *ThreadPoolStats) void {
        _ = self.total_tasks_executed.fetchAdd(1, .acq_rel);
    }

    pub fn recordWorkSteal(self: *ThreadPoolStats) void {
        _ = self.total_work_stolen.fetchAdd(1, .acq_rel);
    }

    pub fn print(self: *const ThreadPoolStats) void {
        std.debug.print("=== Thread Pool Statistics ===\n", .{});
        std.debug.print("Total Tasks: {}\n", .{self.total_tasks_executed.load(.acquire)});
        std.debug.print("Work Stolen: {}\n", .{self.total_work_stolen.load(.acquire)});
        std.debug.print("Avg Queue Depth: {d:.2}\n", .{self.average_queue_depth});
        std.debug.print("CPU Utilization: {d:.1}%\n", .{self.cpu_utilization * 100.0});
        std.debug.print("===============================\n", .{});
    }
};
