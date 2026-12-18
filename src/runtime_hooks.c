// SPDX-FileCopyrightText: Copyright 2026 Mark Hall
// Modified by dan-yee-yee, December 2026.
/* Guest function hooks: one lock around the two engine paths that write the immediate graphics
 * context (load race, MACOS_BACKLOG "Load crash: root cause").
 *
 * During a load the main thread records cloth/texture setup dispatches (0xebb960, called from
 * 0x2276501) straight into GXRenderThread's immediate context, with no lock: on the PS4 that
 * step ends before the render thread's next vblank-paced frame job (0x2199af0) starts. Under
 * Rosetta the step can outlast the vblank, both threads then write the same command buffer and
 * the GPU gets interleaved packets. Both functions are hooked at their entry and run under one
 * lock, so the frame job waits for the setup step and the other way round. A wait gives up
 * after LOCK_TIMEOUT_MS (reported) and runs the function anyway: a hidden dependency between
 * the two must not hang the game.
 *
 * A hooked function's first instructions (position-independent, checked byte for byte) move
 * into a stub that jumps back to the rest of the function; its entry becomes an absolute jump
 * to the common hook, which takes the lock, calls the stub and releases the lock. Neither
 * function takes stack arguments (checked in the disassembly), so the extra return address the
 * hook puts on the stack does not move any. BB_CONTEXT_LOCK=0 leaves the game unpatched.
 *
 * Observer hooks use the same entry but take no lock: they look at the arguments before the call
 * and the return value after it. They watch the render thread's per-frame command pool (#34,
 * #37, #38, #54): worker threads copy deferred draw records into a list whose payload comes from
 * a fixed 256 KiB linear heap per frame (carved once by the renderer, 0x2195c09/0x2195c46). The
 * flip (0x2198fd0) swaps the two lists and resets the other one's heap; an allocation from a full
 * heap returns NULL (0xe453b0), and the draw command at 0x21d5a80 copies into it unchecked: the
 * memmove crash. The observers log the pool's high-water mark, and an allocation that fails on
 * one of the two frame heaps gets memory from a spare pool of ours instead (16 MiB per heap,
 * reused once the game resets that heap: its next allocation starts at the heap's beginning).
 * Normal frames use a few KiB of the 256 (Forbidden Woods: 8 KiB peak), so the crashing frames
 * are rare spikes; the spare pool turns them into a log line. BB_FRAME_POOL=0 leaves the hooks
 * out; BB_FRAME_POOL_TEST=<KiB> treats frame heap allocations past that much as failed, to
 * exercise the spare pool. */
#define _GNU_SOURCE
#include "runtime.h"

#include <errno.h>
#include <fcntl.h>
#include <inttypes.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#if defined(__x86_64__)

#define LOCK_TIMEOUT_MS 100
#define MAX_REPORTS 24

/* The argument registers as bb_hook_common saved them (lowest address first). */
typedef struct HookArgs {
    uint64_t r9, r8, rcx, rdx, rsi, rdi;
} HookArgs;

typedef struct Hook {
    void *original;            /* the moved prologue + jump back: read by the asm at offset 0 */
    const char *name;
    uint64_t offset;           /* image offset of the function */
    unsigned char prologue[24];
    unsigned prologue_size;
    _Atomic uint64_t calls, waits, wait_ns, timeouts;
    /* Observer hooks (no lock): called before the original with its arguments, and after it with
     * its return value. */
    void (*before)(const HookArgs *args);
    uint64_t (*after)(uint64_t ret); /* returns the value the caller gets */
    /* Index in prologue of a `lea rax, [rip+disp32]` (48 8d 05): not position independent, so the
     * stub gets `movabs rax, <the address it points to>` in its place. 0 = none. */
    unsigned lea_rax_at;
} Hook;

static void frame_pool_flip(const HookArgs *args);
static void linear_heap_alloc_args(const HookArgs *args);
static uint64_t linear_heap_alloc_result(uint64_t ret);
static void event_flag_set(const HookArgs *args);

static Hook hooks[] = {
    /* push rbp; mov rbp,rsp; push r15; push r14; push r13; push r12; push rbx; sub rsp,0x58 */
    {NULL, "main thread's GPU setup", 0xebb960,
     {0x55, 0x48, 0x89, 0xe5, 0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54, 0x53, 0x48, 0x83,
      0xec, 0x58},
     17, 0, 0, 0, 0, NULL, NULL, 0},
    /* push rbp; mov rbp,rsp; push r15; push r14; push rbx; sub rsp,0x38; mov rbx,rsi */
    {NULL, "GXRenderThread frame", 0x2199af0,
     {0x55, 0x48, 0x89, 0xe5, 0x41, 0x57, 0x41, 0x56, 0x53, 0x48, 0x83, 0xec, 0x38, 0x48, 0x89,
      0xf3},
     16, 0, 0, 0, 0, NULL, NULL, 0},
    /* The render thread's other job: its loop (0x21b69ea) runs the task at this+0x20 through
     * its first virtual method, outside the frame job, and this one records the frame's draw
     * list into the same immediate context (0x219d271 -> 0x21b2fb0). The overlap that still got
     * through the lock (MACOS_BACKLOG 2026-10-17; caught again 2026-10-19 loading a save: the
     * main thread in 0xebb960 under the lock, the render thread at 0x219d276 called from
     * 0x21b6a58) came this way. (this, esi): no stack arguments.
     * push rbp; mov rbp,rsp; push r15; push r14; push r12; push rbx; mov r14d,esi; mov r12,rdi */
    {NULL, "GXRenderThread task", 0x219d220,
     {0x55, 0x48, 0x89, 0xe5, 0x41, 0x57, 0x41, 0x56, 0x41, 0x54, 0x53, 0x41, 0x89, 0xf6, 0x49,
      0x89, 0xfc},
     17, 0, 0, 0, 0, NULL, NULL, 0},
    /* The main thread's frame work on GXRenderThread's immediate context: (rdi, rsi, rdx), no
     * stack arguments. During the opening movie of a new game the main thread records into that
     * context from here (directly at 0x28feb09 / 0x28feb40, and through 0x21696c0 -> 0x26bc2e0
     * -> 0x26bc320, the draw list), outside 0xebb960, while GXRenderThread's frame job uses it.
     * Slowed down (16 busy processes on an M4 Max, 2026-10-25) that froze the game (#46: no new
     * frame for 30 s) or crashed the draw list on a null item (#84, #24: signal 11 at 0x26c01c3,
     * address 0xd2); 16-18 GB Macs hit it without help. Locking 0x21696c0 alone still crashed.
     * push rbp; mov rbp,rsp; push r15; push r14; push r13; push r12; push rbx; and rsp,-0x20 */
    {NULL, "main thread's frame on the render context", 0x28fe7c0,
     {0x55, 0x48, 0x89, 0xe5, 0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54, 0x53, 0x48, 0x81,
      0xe4, 0xe0, 0xff, 0xff, 0xff},
     20, 0, 0, 0, 0, NULL, NULL, 0},
    /* The render frame flip: (R), no stack arguments. Before it runs, R->0x360[R->0x380] is the
     * list this frame filled.
     * push rbp; mov rbp,rsp; push r15; push r14; push r13; push r12; push rbx; sub rsp,0x3088 */
    {NULL, "render frame flip", 0x2198fd0,
     {0x55, 0x48, 0x89, 0xe5, 0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54, 0x53, 0x48, 0x81,
      0xec, 0x88, 0x30, 0x00, 0x00},
     20, 0, 0, 0, 0, frame_pool_flip, NULL, 0},
    /* Linear heap allocate: (heap, size, align) -> pointer or NULL, no stack arguments.
     * push rbp; mov rbp,rsp; push r15; push r14; push r12; push rbx; mov r15,rdx */
    {NULL, "linear heap allocate", 0xe453b0,
     {0x55, 0x48, 0x89, 0xe5, 0x41, 0x57, 0x41, 0x56, 0x41, 0x54, 0x53, 0x49, 0x89, 0xd7},
     14, 0, 0, 0, 0, linear_heap_alloc_args, linear_heap_alloc_result, 0},
    /* SetEventFlag(unused, flag in esi, on in dl), no stack arguments: the game's event-flag
     * setter (BBSC PartyGhostSetEventFlagOffset; leaf, writes the bit inline). Observer for the
     * quest tracker: logs each flag change to BB_EVENT_FILE (see event_flag_set); only hooked
     * when that variable is set.
     * push rbp; mov rbp,rsp; push r14; push rbx; mov r14d,esi; lea rax,[rip+disp32] */
    {NULL, "SetEventFlag", 0x132e5a0,
     {0x55, 0x48, 0x89, 0xe5, 0x41, 0x56, 0x53, 0x41, 0x89, 0xf6, 0x48, 0x8d, 0x05, 0x27, 0xcb,
      0x20, 0x04},
     17, 0, 0, 0, 0, event_flag_set, NULL, 10},
};
#define HOOK_COUNT (sizeof(hooks) / sizeof(hooks[0]))

static int changes_bytes(uint64_t offset, const unsigned char *data, size_t size,
                         uint64_t start, const unsigned char *expected, size_t length) {
    if (offset>=start+length || start>=offset+size) return 0;
    uint64_t first=offset>start ? offset : start;
    uint64_t end=offset+size<start+length ? offset+size : start+length;
    return memcmp(data+(first-offset),expected+(first-start),(size_t)(end-first))!=0;
}

const char *runtime_patch_conflict(uint64_t offset, const unsigned char *data, size_t size) {
    if (size>UINT64_MAX-offset) return "overflowing patch range";
    /* REA: replacing this CALL with RET leaves the function's saved stack in
       place. The original timed-wait call is required in every timing mode. */
    static const unsigned char timed_call[]={0xe8,0xa2,0xce,0xb3,0x00};
    if (changes_bytes(offset,data,size,0x2483ec1-0x400000,timed_call,sizeof(timed_call)))
        return "timed condition wait";
    const char *env=getenv("BB_CONTEXT_LOCK");
    const int lock_off=env && env[0]=='0';
    env=getenv("BB_FRAME_POOL");
    const int pool_off=env && env[0]=='0';
    env=getenv("BB_MOVIE_LOCK");
    const int movie_off=env && env[0]=='0';
    for (size_t i=0;i<HOOK_COUNT;++i) {
        const Hook *h=&hooks[i];
        if (h->before ? pool_off : lock_off) continue;
        if (h->offset==0x28fe7c0 && movie_off) continue;
        if (changes_bytes(offset,data,size,h->offset,h->prologue,h->prologue_size)) return h->name;
    }
    return NULL;
}

static pthread_mutex_t lock_mutex = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t lock_cond = PTHREAD_COND_INITIALIZER;
static pthread_t lock_holder;
static int lock_held;
static unsigned lock_depth;
static const Hook *lock_holder_hook;
static _Atomic unsigned reports;

static uint64_t now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000u + (uint64_t)ts.tv_nsec;
}

/* The frame pool, read at each flip. A linear heap: +0x08 begin, +0x18 cursor, +0x20 limit,
 * +0x30 allocations; a list: +0x38 records, +0x3c capacity, +0x78 its chunked arena (+0 the
 * heap, +0x10 chunks, +0x14 allocations). Pointers are checked against the guest's user range
 * before they are read: a layout surprise must not crash the game. */
static int guest_pointer(uint64_t p) { return p >= 0x400000 && p < 0x10000000000ull && !(p & 7); }

static _Atomic uint64_t pool_flips, pool_peak_used, pool_peak_records, pool_failures;
static _Atomic uint64_t pool_size;
static uint64_t pool_last_report_ns;
static unsigned pool_reported_tenths;

/* The two frame lists' heaps, as the flip finds them, each with its spare pool. */
#define SPARE_SIZE (16ull << 20)
typedef struct Spare {
    _Atomic uint64_t heap;
    _Atomic uint64_t base, used, served;
} Spare;
static Spare spares[2];
static _Atomic uint64_t spare_allocations, spare_bytes, spare_resets;
static uint64_t pool_test_limit;

static Spare *frame_heap_spare(uint64_t heap) {
    for (int i = 0; i < 2; ++i)
        if (atomic_load_explicit(&spares[i].heap, memory_order_acquire) == heap) return &spares[i];
    return NULL;
}

static void frame_pool_flip(const HookArgs *args) {
    uint64_t r = args->rdi;
    atomic_fetch_add_explicit(&pool_flips, 1, memory_order_relaxed);
    if (!guest_pointer(r)) return;
    int32_t index = *(const int32_t *)(uintptr_t)(r + 0x380);
    if (index != 0 && index != 1) return;
    for (int i = 0; i < 2; ++i) {
        uint64_t l = *(const uint64_t *)(uintptr_t)(r + 0x360 + 8 * (uint64_t)i);
        uint64_t h = guest_pointer(l) ? *(const uint64_t *)(uintptr_t)(l + 0x78) : 0;
        if (guest_pointer(h) && atomic_load_explicit(&spares[i].heap, memory_order_relaxed) != h)
            atomic_store_explicit(&spares[i].heap, h, memory_order_release);
    }
    uint64_t list = *(const uint64_t *)(uintptr_t)(r + 0x360 + 8 * (uint64_t)index);
    if (!guest_pointer(list)) return;
    uint64_t heap = *(const uint64_t *)(uintptr_t)(list + 0x78);
    if (!guest_pointer(heap)) return;
    uint64_t begin = *(const uint64_t *)(uintptr_t)(heap + 0x08);
    uint64_t cursor = *(const uint64_t *)(uintptr_t)(heap + 0x18);
    uint64_t limit = *(const uint64_t *)(uintptr_t)(heap + 0x20);
    if (cursor < begin || limit < cursor || limit - begin > (64ull << 20)) return;
    uint64_t used = cursor - begin, size = limit - begin;
    uint64_t records = (uint32_t) * (const int32_t *)(uintptr_t)(list + 0x38);
    uint64_t capacity = (uint32_t) * (const int32_t *)(uintptr_t)(list + 0x3c);
    atomic_store_explicit(&pool_size, size, memory_order_relaxed);
    if (records > atomic_load_explicit(&pool_peak_records, memory_order_relaxed))
        atomic_store_explicit(&pool_peak_records, records, memory_order_relaxed);
    if (used <= atomic_load_explicit(&pool_peak_used, memory_order_relaxed) || !size) return;
    atomic_store_explicit(&pool_peak_used, used, memory_order_relaxed);
    /* A new high-water mark: reported when it crosses the next tenth of the heap, or at most
     * every 10 s otherwise. */
    unsigned tenths = (unsigned)(used * 10 / size);
    uint64_t now = now_ns();
    if (tenths > pool_reported_tenths || now - pool_last_report_ns > 10000000000ull) {
        pool_reported_tenths = tenths > pool_reported_tenths ? tenths : pool_reported_tenths;
        pool_last_report_ns = now;
        fprintf(stderr, "Frame pool: new peak %" PRIu64 " of %" PRIu64 " KiB (%u%%), %" PRIu64 " of %" PRIu64
                " records, frame %" PRIu64 "\n", used >> 10, size >> 10, (unsigned)(used * 100 / size), records,
                capacity, atomic_load_explicit(&pool_flips, memory_order_relaxed));
    }
}

static _Thread_local HookArgs heap_args;

static void linear_heap_alloc_args(const HookArgs *args) {
    heap_args = *args;
    /* The first allocation after the game reset a frame heap: the records the spare pool served
     * for that heap's previous frame are gone with it, so the spare pool starts over too. */
    Spare *spare = frame_heap_spare(args->rdi);
    if (spare && atomic_load_explicit(&spare->used, memory_order_relaxed) &&
        *(const uint64_t *)(uintptr_t)(args->rdi + 0x18) == *(const uint64_t *)(uintptr_t)(args->rdi + 0x08)) {
        atomic_store_explicit(&spare->used, 0, memory_order_relaxed);
        atomic_fetch_add_explicit(&spare_resets, 1, memory_order_relaxed);
    }
}

/* Bump allocation from a frame heap's spare pool (allocated on first use); 0 when it is full. */
static uint64_t spare_alloc(Spare *spare, uint64_t size, uint64_t align) {
    uint64_t base = atomic_load_explicit(&spare->base, memory_order_acquire);
    if (!base) {
        void *memory = runtime_low_alloc_aligned(SPARE_SIZE, 4096);
        if (!memory) return 0;
        uint64_t expected = 0;
        if (!atomic_compare_exchange_strong(&spare->base, &expected, (uint64_t)(uintptr_t)memory))
            base = expected; /* another thread won; this block stays unused */
        else
            base = (uint64_t)(uintptr_t)memory;
    }
    if (!align || (align & (align - 1))) align = 16;
    uint64_t used = atomic_load_explicit(&spare->used, memory_order_relaxed), start;
    do {
        start = (used + align - 1) & ~(align - 1);
        if (start + size > SPARE_SIZE || start + size < start) return 0;
    } while (!atomic_compare_exchange_weak(&spare->used, &used, start + size));
    return base + start;
}

static uint64_t linear_heap_alloc_result(uint64_t ret) {
    uint64_t heap = heap_args.rdi;
    Spare *spare = frame_heap_spare(heap);
    if (!spare) return ret;
    if (ret && pool_test_limit) {
        uint64_t begin = *(const uint64_t *)(uintptr_t)(heap + 0x08);
        if (ret + heap_args.rsi - begin <= pool_test_limit) return ret;
    } else if (ret) {
        return ret;
    }
    uint64_t served = spare_alloc(spare, heap_args.rsi, heap_args.rdx);
    if (served) {
        atomic_fetch_add_explicit(&spare_allocations, 1, memory_order_relaxed);
        atomic_fetch_add_explicit(&spare_bytes, heap_args.rsi, memory_order_relaxed);
    }
    uint64_t failures = atomic_fetch_add_explicit(&pool_failures, 1, memory_order_relaxed) + 1;
    if (failures <= 16 || !served) {
        uint64_t begin = *(const uint64_t *)(uintptr_t)(heap + 0x08);
        uint64_t cursor = *(const uint64_t *)(uintptr_t)(heap + 0x18);
        uint64_t limit = *(const uint64_t *)(uintptr_t)(heap + 0x20);
        char thread[64] = "?";
        if (pthread_getname_np(pthread_self(), thread, sizeof(thread)) || !thread[0])
            snprintf(thread, sizeof(thread), "%p", (void *)pthread_self());
        fprintf(stderr, "Frame pool: frame heap 0x%" PRIx64 " full: %" PRIu64 " bytes (align %" PRIu64 ") asked, %" PRIu64
                " of %" PRIu64 " KiB used, thread %s, frame %" PRIu64 "%s\n", heap, heap_args.rsi, heap_args.rdx,
                (cursor - begin) >> 10, (limit - begin) >> 10, thread,
                atomic_load_explicit(&pool_flips, memory_order_relaxed),
                served ? ": served from the spare pool" : ": the spare pool is full too");
    }
    return served ? served : ret;
}

/* SetEventFlag observer: one JSON line per flag CHANGE (a flag set to the value it last had is
 * skipped) appended to BB_EVENT_FILE: {"flag":N,"on":0|1,"ms":<unix ms>}. The API server tails the
 * file and updates quest progress. Runs on whatever game thread sets the flag: one O_APPEND
 * write(2) per line (atomic for short lines), no locks, no allocation. */
#define EVENT_SEEN 4096
static _Atomic int event_fd = -2;          /* -2 = not opened yet, -1 = failed/disabled */
static _Atomic int8_t event_seen[EVENT_SEEN]; /* last value by flag % EVENT_SEEN: 0 unknown, 1 off, 2 on */
static _Atomic int32_t event_key[EVENT_SEEN];

static int event_open(void) {
    int fd = atomic_load_explicit(&event_fd, memory_order_acquire);
    if (fd != -2) return fd;
    const char *path = getenv("BB_EVENT_FILE");
    fd = path && path[0] ? open(path, O_WRONLY | O_CREAT | O_APPEND, 0644) : -1;
    int expected = -2;
    if (!atomic_compare_exchange_strong(&event_fd, &expected, fd)) {
        if (fd >= 0) close(fd);
        return expected;
    }
    return fd;
}

static void event_flag_set(const HookArgs *args) {
    int fd = event_open();
    if (fd < 0) return;
    int32_t flag = (int32_t)(uint32_t)args->rsi;
    int on = (args->rdx & 0xff) != 0;
    if (flag < 0) return;
    unsigned slot = (unsigned)flag % EVENT_SEEN;
    int8_t want = on ? 2 : 1;
    if (atomic_load_explicit(&event_key[slot], memory_order_relaxed) == flag &&
        atomic_load_explicit(&event_seen[slot], memory_order_relaxed) == want)
        return;
    atomic_store_explicit(&event_key[slot], flag, memory_order_relaxed);
    atomic_store_explicit(&event_seen[slot], want, memory_order_relaxed);
    struct timespec ts;
    clock_gettime(CLOCK_REALTIME, &ts);
    char line[96];
    int n = snprintf(line, sizeof(line), "{\"flag\":%d,\"on\":%d,\"ms\":%lld}\n", flag, on,
                     (long long)ts.tv_sec * 1000 + ts.tv_nsec / 1000000);
    if (n > 0 && write(fd, line, (size_t)n) < 0) { /* best effort */ }
}

/* Command channel IN (API -> port): BB_CMD_FILE, one JSON line per command appended by the API
 * server, e.g. {"id":7,"cmd":"warp","lamp_id":2102950,"ms":<unix ms>}. Polled from the HLE pad read
 * (runtime_pad.c: the game reads the pad every frame from its own loop). NOT the frame hook 0x28FE7C0 (only
 * called during movies/loads) and NOT SetEventFlag (only fires when a flag changes). Only one command exists: "warp" calls
 * WarpNextStage_Bonfire (0x132E050; (unused, int lamp_id): fills the warp request with area<<24 |
 * block<<16 and the id, then starts the load; the lamp ids are the ones in data/lamps.json).
 * Safety: off unless BB_CMD_FILE is set (and the frame hook is installed); starts at the file's end
 * (old commands never replay); stale commands (> CMD_MAX_AGE_MS) are dropped; lamp ids outside
 * [1000000, 99999999] are refused; BB_CMD_DRYRUN=1 only logs. Each command gets a line in
 * BB_CMD_FILE.ack: {"id":N,"status":"called|dryrun|refused|stale","ms":<unix ms>}. */
#define CMD_WARP_FN 0x132e050
#define CMD_MAX_AGE_MS 15000
static unsigned char *g_image;
static char cmd_path[1024], cmd_ack_path[1100];
static int cmd_enabled, cmd_dryrun, cmd_fd = -1;
static off_t cmd_off;
static char cmd_partial[512];
static size_t cmd_partial_len;

static long long unix_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_REALTIME, &ts);
    return (long long)ts.tv_sec * 1000 + ts.tv_nsec / 1000000;
}

static void cmd_ack(long long id, const char *status) {
    int fd = open(cmd_ack_path, O_WRONLY | O_CREAT | O_APPEND, 0644);
    if (fd < 0) return;
    char line[160];
    int n = snprintf(line, sizeof(line), "{\"id\":%lld,\"status\":\"%s\",\"ms\":%lld}\n", id, status, unix_ms());
    if (n > 0 && write(fd, line, (size_t)n) < 0) { /* best effort */ }
    close(fd);
}

static int cmd_num(const char *line, const char *key, long long *out) {
    const char *p = strstr(line, key);
    if (!p) return 0;
    p += strlen(key);
    char *end;
    long long v = strtoll(p, &end, 10);
    if (end == p) return 0;
    *out = v;
    return 1;
}

/* Placement-aware warp (community method, BBSC-Yharnam-Together `StartTripToLamp` / `WarpGuestToLampPoint`, game 1.09; the
 * prologues below were checked in our eboot). WarpNextStage_Bonfire (0x132E050) only writes GlobalState +0xC (area/block) and +0x10
 * (id) and starts the stage load; where the player ARRIVES is chosen later by the placement selector from GlobalState +0x1528
 * (the return point the game last stored) or, when +0x1520 is set, from the "forced summon" placement (+0x14C4 map, +0x14D0 pos,
 * +0x14E0 orientation). Calling it alone left the arrival at the map origin (0, y, 0) with no collision: the player fell to
 * death (2/2 live runs). So: store the target lamp as the return point (+0x1528), and when the API gave the lamp's position,
 * force that placement (Set* calls, selector, StageTransition 0x13CDE30) like the community does; any failure falls back to the
 * plain warp with only +0x1528 set. GlobalState = *(image + 0x5556678). The forced-placement byte (+0x1520) is spent after the
 * arrival: the API sends {"cmd":"warp_clear"}. Side effect (same as the community's): the next death respawns at that lamp. */
#define GLOBAL_STATE_PTR 0x5556678
#define FN_SET_FORCED_MAP 0x156cf10
#define FN_SET_FORCED_POS 0x156cf20
#define FN_SET_FORCED_ORI 0x156cf40
#define FN_SET_FORCED_WARP 0x156cf60
#define FN_SELECT_PLACEMENT 0x1332bc0
#define FN_STAGE_TRANSITION 0x13cde30

static int fn_matches(uint64_t off, const unsigned char *bytes, size_t n) {
    return memcmp(g_image + off, bytes, n) == 0;
}

static uint64_t global_state(void) {
    uint64_t g = *(const uint64_t *)(uintptr_t)(g_image + GLOBAL_STATE_PTR);
    return g >= 0x10000 && g < 0x10000000000ull && !(g & 15) ? g : 0;
}

/* Returns "called_placed", "called_fallback" or "refused". */
static const char *warp_placed(long long lamp, int have_place, uint32_t packed, float x, float y, float z, float heading) {
    static const unsigned char p_map[] = {0x48, 0x8b, 0x05, 0x61, 0x97, 0xfe, 0x03, 0x8b};
    static const unsigned char p_pos[] = {0x48, 0x8b, 0x05, 0x51, 0x97, 0xfe, 0x03, 0xc5};
    static const unsigned char p_ori[] = {0x48, 0x8b, 0x05, 0x31, 0x97, 0xfe, 0x03, 0xc5};
    static const unsigned char p_warp[] = {0x48, 0x8b, 0x05, 0x11, 0x97, 0xfe, 0x03, 0xc6};
    static const unsigned char p_sel[] = {0x55, 0x48, 0x89, 0xe5, 0x41, 0x57, 0x41, 0x56};
    static const unsigned char p_stage[] = {0x55, 0x48, 0x89, 0xe5, 0x41, 0x57, 0x41, 0x56};
    uint64_t g = global_state();
    typedef void (*WarpFn)(void *, int);
    if (!g) {
        fprintf(stderr, "Command: warp: GlobalState not found; plain warp\n");
        ((WarpFn)(uintptr_t)(g_image + CMD_WARP_FN))(NULL, (int)lamp);
        return "called_fallback";
    }
    *(int32_t *)(uintptr_t)(g + 0x1528) = (int32_t)lamp;  /* return point = the target lamp */
    *(uint8_t *)(uintptr_t)(g + 0x1520) = 0;
    int ok = have_place && *(const uint8_t *)(uintptr_t)(g + 0x08) == 0 && fn_matches(FN_SET_FORCED_MAP, p_map, sizeof p_map) &&
             fn_matches(FN_SET_FORCED_POS, p_pos, sizeof p_pos) && fn_matches(FN_SET_FORCED_ORI, p_ori, sizeof p_ori) &&
             fn_matches(FN_SET_FORCED_WARP, p_warp, sizeof p_warp) && fn_matches(FN_SELECT_PLACEMENT, p_sel, sizeof p_sel) &&
             fn_matches(FN_STAGE_TRANSITION, p_stage, sizeof p_stage);
    if (ok) {
        float pos[4] = {x, y, z, 1.0f}, ori[4] = {0.0f, heading, 0.0f, 0.0f};
        memcpy((void *)(uintptr_t)(g + 0x14c4), &packed, 4);
        memcpy((void *)(uintptr_t)(g + 0x14d0), pos, 16);
        memcpy((void *)(uintptr_t)(g + 0x14e0), ori, 16);
        ((void (*)(const void *))(uintptr_t)(g_image + FN_SET_FORCED_POS))((const void *)(uintptr_t)(g + 0x14d0));
        ((void (*)(const void *))(uintptr_t)(g_image + FN_SET_FORCED_ORI))((const void *)(uintptr_t)(g + 0x14e0));
        ((void (*)(const void *))(uintptr_t)(g_image + FN_SET_FORCED_MAP))((const void *)(uintptr_t)(g + 0x14c4));
        ((void (*)(void))(uintptr_t)(g_image + FN_SET_FORCED_WARP))();
        int selected = ((int (*)(uint64_t, int))(uintptr_t)(g_image + FN_SELECT_PLACEMENT))(0, -1) & 0xff;
        if (selected && *(const uint32_t *)(uintptr_t)(g + 0x0c) == packed) {
            fprintf(stderr, "Command: warp lamp %lld placed at (%.1f, %.1f, %.1f) map %#x -> StageTransition\n", lamp, x, y, z, packed);
            ((int (*)(void))(uintptr_t)(g_image + FN_STAGE_TRANSITION))();
            return "called_placed";
        }
        fprintf(stderr, "Command: warp lamp %lld: placement not accepted (selected=%d, map %#x vs %#x); plain warp\n", lamp, selected,
                *(const uint32_t *)(uintptr_t)(g + 0x0c), packed);
        *(uint8_t *)(uintptr_t)(g + 0x1520) = 0;
    }
    ((WarpFn)(uintptr_t)(g_image + CMD_WARP_FN))(NULL, (int)lamp);
    return "called_fallback";
}

/* "setflag": set ONE event flag through the game's own setter SetEventFlag(unused, flag, on) (0x132E5A0, the function the
 * observer hook above watches; BBSC calls it the same way). Only the quest-tracker's NPC talk/gift flags are allowed here
 * (Eileen's gestures, gifts, talk-state and stage flags): never boss, door, lamp or item flags. The API only sends flags it just read (so the flag's block
 * is loaded in the store). The call goes through our own hook, so it also shows up in BB_EVENT_FILE. Ack: "set" | "refused". */
static const int32_t SETFLAG_ALLOWED[] = {6744, 6750, 6751, 6754, 9074, 9075, 72410540, 72410541, 1360, 1361};

static const char *cmd_setflag(long long flag, long long on) {
    int allowed = 0;
    for (size_t i = 0; i < sizeof(SETFLAG_ALLOWED) / sizeof(SETFLAG_ALLOWED[0]); ++i)
        if (SETFLAG_ALLOWED[i] == flag) allowed = 1;
    if (!allowed || (on != 0 && on != 1)) {
        fprintf(stderr, "Command: setflag %lld refused: not in the allowlist\n", flag);
        return "refused";
    }
    static const unsigned char original[] = {0x55, 0x48, 0x89, 0xe5, 0x41, 0x56, 0x53, 0x41, 0x89, 0xf6};
    static const unsigned char hooked[] = {0xff, 0x25, 0x00, 0x00, 0x00, 0x00};
    if (!fn_matches(0x132e5a0, original, sizeof original) && !fn_matches(0x132e5a0, hooked, sizeof hooked)) {
        fprintf(stderr, "Command: setflag %lld refused: SetEventFlag does not match 1.09\n", flag);
        return "refused";
    }
    fprintf(stderr, "Command: setflag %lld -> %s\n", flag, on ? "ON" : "off");
    ((void (*)(void *, int, int))(uintptr_t)(g_image + 0x132e5a0))(NULL, (int)flag, (int)on);
    return "set";
}

static int cmd_float(const char *line, const char *key, double *out) {
    const char *p = strstr(line, key);
    if (!p) return 0;
    p += strlen(key);
    char *end;
    double v = strtod(p, &end);
    if (end == p) return 0;
    *out = v;
    return 1;
}

static unsigned char *put_jump(unsigned char *at, uint64_t target);

/* Player movement speed (community: JamesCicada/bb-tools MovementSpeed.cs, game 1.09; prologue bytes checked in our eboot
 * 2026-11-25, behaviour NOT yet verified live). At image+0x1A196BB the movement code does `vmovss xmm0,[r13+0x374]` then
 * `vmulss xmm1,xmm1,[rbx+8]` (14 bytes, no rip-relative operand). The stub runs those two instructions, then, only when r13's
 * actor (r13+8) is the local player (*(image+WORLD_PTR)+0x60), multiplies xmm0 by g_speed_scale. Scale 1.0 = no change. Installed
 * at startup when the command channel is on (never patched while running); {"cmd":"speed","scale":S} sets it, S in [0.1, 5]. */
#define SPEED_HOOK_OFF 0x1a196bb
#define SPEED_WORLD_PTR 0x553e878
#define SPEED_MIN 0.1
#define SPEED_MAX 5.0
static volatile float g_speed_scale = 1.0f;
static int g_speed_hooked;

static void speed_hook_install(unsigned char *image, uint64_t image_size) {
    static const unsigned char orig[14] = {0xc4, 0xc1, 0x7a, 0x10, 0x85, 0x74, 0x03, 0x00, 0x00, 0xc5, 0xf2, 0x59, 0x4b, 0x08};
    if (SPEED_HOOK_OFF + 14 > image_size || memcmp(image + SPEED_HOOK_OFF, orig, sizeof orig)) {
        printf("Speed: 0x%x does not match Bloodborne 1.09; not hooked\n", SPEED_HOOK_OFF);
        return;
    }
    unsigned char *page = mmap(NULL, 4096, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (page == MAP_FAILED) { printf("Speed: no stub page; not hooked\n"); return; }
    unsigned char *p = page, *jz, *jne;
    uint64_t world = (uint64_t)(uintptr_t)(image + SPEED_WORLD_PTR), scale = (uint64_t)(uintptr_t)&g_speed_scale;
#define EMIT(...) do { static const unsigned char b_[] = {__VA_ARGS__}; memcpy(p, b_, sizeof b_); p += sizeof b_; } while (0)
    memcpy(p, orig, sizeof orig); p += sizeof orig;
    EMIT(0x9c, 0x50, 0x48, 0xb8);                    /* pushfq; push rax; movabs rax, <world ptr address> */
    memcpy(p, &world, 8); p += 8;
    EMIT(0x48, 0x8b, 0x00, 0x48, 0x85, 0xc0);        /* mov rax,[rax]; test rax,rax */
    EMIT(0x0f, 0x84); jz = p; p += 4;                /* jz done */
    EMIT(0x48, 0x8b, 0x40, 0x60, 0x49, 0x39, 0x45, 0x08); /* mov rax,[rax+0x60]; cmp [r13+8],rax */
    EMIT(0x0f, 0x85); jne = p; p += 4;               /* jne done */
    EMIT(0x48, 0xb8);                                /* movabs rax, &g_speed_scale */
    memcpy(p, &scale, 8); p += 8;
    EMIT(0xc5, 0xfa, 0x59, 0x00);                    /* vmulss xmm0,xmm0,[rax] */
    int32_t d = (int32_t)(p - (jz + 4)); memcpy(jz, &d, 4);
    d = (int32_t)(p - (jne + 4)); memcpy(jne, &d, 4);
    EMIT(0x58, 0x9d);                                /* done: pop rax; popfq */
    p = put_jump(p, (uint64_t)(uintptr_t)(image + SPEED_HOOK_OFF + 14));
#undef EMIT
    if (mprotect(page, 4096, PROT_READ | PROT_EXEC)) { munmap(page, 4096); printf("Speed: stub page not executable; not hooked\n"); return; }
    put_jump(image + SPEED_HOOK_OFF, (uint64_t)(uintptr_t)page);
    g_speed_hooked = 1;
    printf("Speed: movement hook at 0x%x installed (scale 1.0)\n", SPEED_HOOK_OFF);
}

static void cmd_run(char *line) {
    long long id = -1, lamp = 0, ms = 0;
    char *w = line;  /* JSON from Python has spaces after ':' and ',': none of our keys or values contain one */
    for (const char *r = line; *r; ++r) if (*r != ' ') *w++ = *r;
    *w = 0;
    cmd_num(line, "\"id\":", &id);
    if (strstr(line, "\"cmd\":\"save\"")) {
        /* The game's own SaveRequest (0x1336DA0; the Lua/EMEVD "SaveRequest" binding, found by the "SaveRequest" string xref at
         * 0x1342F89): no arguments; when GlobalState +0x1578 is set it raises the request bytes +0x1548, +0x1547, +0x1549 and
         * the game's save step writes the slot. Our flag writes do not ask for a save, so a reset is lost on a kill-relaunch
         * unless this runs after it. Ack: "saved" | "nosave" (saving not allowed right now) | "refused". */
        static const unsigned char original[] = {0x55, 0x48, 0x89, 0xe5, 0x48, 0x8d, 0x05, 0x1d};
        uint64_t g = global_state();
        if (!fn_matches(0x1336da0, original, sizeof original) || !g) { cmd_ack(id, "refused"); return; }
        if (!*(const uint8_t *)(uintptr_t)(g + 0x1578)) {
            fprintf(stderr, "Command: save: not allowed right now (GlobalState +0x1578 = 0)\n");
            cmd_ack(id, "nosave");
            return;
        }
        if (cmd_dryrun) { cmd_ack(id, "dryrun"); return; }
        fprintf(stderr, "Command: save -> SaveRequest\n");
        ((void (*)(void))(uintptr_t)(g_image + 0x1336da0))();
        cmd_ack(id, "saved");
        return;
    }
    if (strstr(line, "\"cmd\":\"setflag\"")) {
        long long flag = 0, on = -1, sms = 0;
        if (!cmd_num(line, "\"flag\":", &flag) || !cmd_num(line, "\"on\":", &on)) { cmd_ack(id, "refused"); return; }
        if (cmd_num(line, "\"ms\":", &sms) && llabs(unix_ms() - sms) > CMD_MAX_AGE_MS) { cmd_ack(id, "stale"); return; }
        if (cmd_dryrun) { fprintf(stderr, "Command: setflag %lld (dry run)\n", flag); cmd_ack(id, "dryrun"); return; }
        cmd_ack(id, cmd_setflag(flag, on));
        return;
    }
    if (strstr(line, "\"cmd\":\"warp_clear\"")) {  /* the arrival is done: the forced-placement byte is spent */
        uint64_t g = global_state();
        if (g) *(uint8_t *)(uintptr_t)(g + 0x1520) = 0;
        cmd_ack(id, "cleared");
        return;
    }
    if (strstr(line, "\"cmd\":\"speed\"")) {
        double sc = 0;
        char st[48];
        if (!g_speed_hooked || !cmd_float(line, "\"scale\":", &sc) || !(sc >= SPEED_MIN && sc <= SPEED_MAX)) {
            fprintf(stderr, "Command: speed refused (hooked=%d)\n", g_speed_hooked);
            cmd_ack(id, g_speed_hooked ? "refused" : "refused_nohook");
            return;
        }
        if (cmd_num(line, "\"ms\":", &ms) && llabs(unix_ms() - ms) > CMD_MAX_AGE_MS) { cmd_ack(id, "stale"); return; }
        if (cmd_dryrun) { cmd_ack(id, "dryrun"); return; }
        g_speed_scale = (float)sc;
        snprintf(st, sizeof st, "speed=%.3f", (double)g_speed_scale);  /* read back from the variable the stub reads */
        fprintf(stderr, "Command: %s\n", st);
        cmd_ack(id, st);
        return;
    }
    if (!strstr(line, "\"cmd\":\"warp\"") || !cmd_num(line, "\"lamp_id\":", &lamp)) {
        cmd_ack(id, "refused");
        return;
    }
    if (lamp < 1000000 || lamp > 99999999) {
        fprintf(stderr, "Command: warp %lld refused: lamp id out of range\n", lamp);
        cmd_ack(id, "refused");
        return;
    }
    if (cmd_num(line, "\"ms\":", &ms) && llabs(unix_ms() - ms) > CMD_MAX_AGE_MS) {
        fprintf(stderr, "Command: warp %lld dropped: stale\n", lamp);
        cmd_ack(id, "stale");
        return;
    }
    if (cmd_dryrun) {
        fprintf(stderr, "Command: warp lamp %lld (dry run, not called)\n", lamp);
        cmd_ack(id, "dryrun");
        return;
    }
    double px = 0, py = 0, pz = 0, ph = 0;
    long long packed = 0;
    int have_place = cmd_float(line, "\"x\":", &px) && cmd_float(line, "\"y\":", &py) && cmd_float(line, "\"z\":", &pz) &&
                     cmd_num(line, "\"packed\":", &packed) && packed > 0 && packed <= 0xffffffffll;
    cmd_float(line, "\"heading\":", &ph);
    fprintf(stderr, "Command: warp lamp %lld (placement %s)\n", lamp, have_place ? "given" : "none");
    cmd_ack(id, warp_placed(lamp, have_place, (uint32_t)packed, (float)px, (float)py, (float)pz, (float)ph));
}

static atomic_flag cmd_busy = ATOMIC_FLAG_INIT;
static void cmd_poll_locked(void);
void runtime_cmd_poll(void) {
    if (!cmd_enabled) return;
    if (atomic_flag_test_and_set_explicit(&cmd_busy, memory_order_acquire)) return;  /* another thread is in it */
    cmd_poll_locked();
    atomic_flag_clear_explicit(&cmd_busy, memory_order_release);
}

static void cmd_poll_locked(void) {
    static unsigned long polls;
    ++polls;
    if (polls == 1 || polls == 100 || polls % 1800 == 0) {
        char thread[64] = "?";
        if (pthread_getname_np(pthread_self(), thread, sizeof(thread)) || !thread[0])
            snprintf(thread, sizeof(thread), "%p", (void *)pthread_self());
        fprintf(stderr, "Command: polled %lu times from the pad read (thread %s, %lld ms)\n", polls, thread, unix_ms());
    }
    if (cmd_fd < 0) {
        cmd_fd = open(cmd_path, O_RDONLY | O_CREAT, 0644);
        if (cmd_fd < 0) { cmd_enabled = 0; return; }
        struct stat st;
        cmd_off = fstat(cmd_fd, &st) == 0 ? st.st_size : 0;  /* skip what is already there */
        return;
    }
    struct stat st;
    if (fstat(cmd_fd, &st) != 0) return;
    if (st.st_size < cmd_off) { cmd_off = 0; cmd_partial_len = 0; }  /* truncated: start over */
    if (st.st_size == cmd_off) return;
    char buf[512];
    ssize_t n = pread(cmd_fd, buf, sizeof(buf), cmd_off);
    if (n <= 0) return;
    cmd_off += n;
    for (ssize_t i = 0; i < n; ++i) {
        if (buf[i] == '\n') {
            cmd_partial[cmd_partial_len] = 0;
            if (cmd_partial_len) cmd_run(cmd_partial);
            cmd_partial_len = 0;
        } else if (cmd_partial_len < sizeof(cmd_partial) - 1) {
            cmd_partial[cmd_partial_len++] = buf[i];
        } else {
            cmd_partial_len = 0;  /* oversized line: drop it */
        }
    }
}

/* Tokens: 0 = nothing to release (timed out), 1 = taken, 2 = taken again by its holder,
 * 3 = an observer (no lock). */
uint64_t bb_hook_enter(Hook *hook, const HookArgs *args);
uint64_t bb_hook_enter(Hook *hook, const HookArgs *args) {
    atomic_fetch_add_explicit(&hook->calls, 1, memory_order_relaxed);
    if (hook->before) {
        hook->before(args);
        return 3;
    }
    pthread_t self = pthread_self();
    pthread_mutex_lock(&lock_mutex);
    if (lock_held && pthread_equal(lock_holder, self)) {
        ++lock_depth;
        pthread_mutex_unlock(&lock_mutex);
        return 2;
    }
    uint64_t token = 1;
    if (lock_held) {
        const Hook *other = lock_holder_hook;
        uint64_t start = now_ns(), deadline = start + (uint64_t)LOCK_TIMEOUT_MS * 1000000u;
        while (lock_held) {
            uint64_t now = now_ns();
            if (now >= deadline) break;
            uint64_t left = deadline - now;
            struct timespec wait = {(time_t)(left / 1000000000u), (long)(left % 1000000000u)};
#ifdef __APPLE__
            pthread_cond_timedwait_relative_np(&lock_cond, &lock_mutex, &wait);
#else
            struct timespec abs;
            clock_gettime(CLOCK_REALTIME, &abs);
            abs.tv_sec += wait.tv_sec;
            abs.tv_nsec += wait.tv_nsec;
            if (abs.tv_nsec >= 1000000000) { abs.tv_sec++; abs.tv_nsec -= 1000000000; }
            pthread_cond_timedwait(&lock_cond, &lock_mutex, &abs);
#endif
        }
        uint64_t waited = now_ns() - start;
        atomic_fetch_add_explicit(&hook->waits, 1, memory_order_relaxed);
        atomic_fetch_add_explicit(&hook->wait_ns, waited, memory_order_relaxed);
        if (lock_held) {
            token = 0;
            atomic_fetch_add_explicit(&hook->timeouts, 1, memory_order_relaxed);
        }
        if (atomic_fetch_add_explicit(&reports, 1, memory_order_relaxed) < MAX_REPORTS) {
            fprintf(stderr, "Context lock: %s waited %.2f ms for %s%s (calls %" PRIu64 ", waits %" PRIu64 ")\n",
                    hook->name, (double)waited / 1e6, other ? other->name : "?",
                    token ? "" : ": timed out, running anyway",
                    atomic_load_explicit(&hook->calls, memory_order_relaxed),
                    atomic_load_explicit(&hook->waits, memory_order_relaxed));
        }
    }
    if (token) {
        lock_held = 1;
        lock_holder = self;
        lock_depth = 1;
        lock_holder_hook = hook;
    }
    pthread_mutex_unlock(&lock_mutex);
    return token;
}

/* Returns the value the guest caller gets in rax. */
uint64_t bb_hook_leave(Hook *hook, uint64_t token, uint64_t ret);
uint64_t bb_hook_leave(Hook *hook, uint64_t token, uint64_t ret) {
    if (token == 3) return hook->after ? hook->after(ret) : ret;
    if (!token) return ret;
    pthread_mutex_lock(&lock_mutex);
    if (lock_held && pthread_equal(lock_holder, pthread_self()) && --lock_depth == 0) {
        lock_held = 0;
        lock_holder_hook = NULL;
        pthread_cond_broadcast(&lock_cond);
    }
    pthread_mutex_unlock(&lock_mutex);
    return ret;
}

/* Entry: r11 = Hook*, the guest's return address on the stack (rsp = 8 mod 16). Saves the
 * argument registers around bb_hook_enter (which gets them as a HookArgs at rbp - 64), calls the original through Hook.original (no stack
 * arguments to move), keeps the return registers around bb_hook_leave, and returns rax as
 * bb_hook_leave gives it back. */
__asm__(
    ".text\n"
    ".p2align 4\n"
#ifdef __APPLE__
    "_bb_hook_common:\n"
#else
    "bb_hook_common:\n"
#endif
    "    pushq %rbp\n"
    "    movq %rsp, %rbp\n"
    "    pushq %r11\n"              /* -8: hook */
    "    pushq %rax\n"              /* -16: token (al: vector count of a variadic call) */
    "    pushq %rdi\n"
    "    pushq %rsi\n"
    "    pushq %rdx\n"
    "    pushq %rcx\n"
    "    pushq %r8\n"
    "    pushq %r9\n"
    "    subq $128, %rsp\n"
    "    movdqu %xmm0, 0(%rsp)\n"
    "    movdqu %xmm1, 16(%rsp)\n"
    "    movdqu %xmm2, 32(%rsp)\n"
    "    movdqu %xmm3, 48(%rsp)\n"
    "    movdqu %xmm4, 64(%rsp)\n"
    "    movdqu %xmm5, 80(%rsp)\n"
    "    movdqu %xmm6, 96(%rsp)\n"
    "    movdqu %xmm7, 112(%rsp)\n"
    "    movq %r11, %rdi\n"
    "    leaq -64(%rbp), %rsi\n"
#ifdef __APPLE__
    "    callq _bb_hook_enter\n"
#else
    "    callq bb_hook_enter\n"
#endif
    "    movq -16(%rbp), %r11\n"    /* the caller's rax back, the token in its slot */
    "    movq %rax, -16(%rbp)\n"
    "    movq %r11, %rax\n"
    "    movdqu 0(%rsp), %xmm0\n"
    "    movdqu 16(%rsp), %xmm1\n"
    "    movdqu 32(%rsp), %xmm2\n"
    "    movdqu 48(%rsp), %xmm3\n"
    "    movdqu 64(%rsp), %xmm4\n"
    "    movdqu 80(%rsp), %xmm5\n"
    "    movdqu 96(%rsp), %xmm6\n"
    "    movdqu 112(%rsp), %xmm7\n"
    "    addq $128, %rsp\n"
    "    popq %r9\n"
    "    popq %r8\n"
    "    popq %rcx\n"
    "    popq %rdx\n"
    "    popq %rsi\n"
    "    popq %rdi\n"               /* rsp = rbp - 16: 0 mod 16 */
    "    movq -8(%rbp), %r11\n"
    "    callq *(%r11)\n"
    "    pushq %rax\n"
    "    pushq %rdx\n"
    "    subq $32, %rsp\n"
    "    movdqu %xmm0, 0(%rsp)\n"
    "    movdqu %xmm1, 16(%rsp)\n"
    "    movq %rax, %rdx\n"
    "    movq -8(%rbp), %rdi\n"
    "    movq -16(%rbp), %rsi\n"
#ifdef __APPLE__
    "    callq _bb_hook_leave\n"
#else
    "    callq bb_hook_leave\n"
#endif
    "    movq %rax, -24(%rbp)\n"   /* the return value the caller gets (an observer may set it) */
    "    movdqu 0(%rsp), %xmm0\n"
    "    movdqu 16(%rsp), %xmm1\n"
    "    addq $32, %rsp\n"
    "    popq %rdx\n"
    "    popq %rax\n"
    "    movq %rbp, %rsp\n"
    "    popq %rbp\n"
    "    retq\n");
extern char bb_hook_common[];

/* jmp qword [rip+0]; .quad target */
static unsigned char *put_jump(unsigned char *at, uint64_t target) {
    static const unsigned char jmp[6] = {0xff, 0x25, 0, 0, 0, 0};
    memcpy(at, jmp, sizeof(jmp));
    memcpy(at + 6, &target, 8);
    return at + 14;
}

static void print_stats(void) {
    if (atomic_load(&pool_flips)) {
        uint64_t size = atomic_load(&pool_size), used = atomic_load(&pool_peak_used);
        fprintf(stderr, "Frame pool: peak %" PRIu64 " of %" PRIu64 " KiB (%u%%), %" PRIu64 " records, %" PRIu64
                " frames, %" PRIu64 " failed allocations (%" PRIu64 " served from the spare pool, %" PRIu64
                " KiB; %" PRIu64 " spare pool reuses)\n", used >> 10, size >> 10,
                size ? (unsigned)(used * 100 / size) : 0, (uint64_t)atomic_load(&pool_peak_records),
                (uint64_t)atomic_load(&pool_flips), (uint64_t)atomic_load(&pool_failures),
                (uint64_t)atomic_load(&spare_allocations), (uint64_t)atomic_load(&spare_bytes) >> 10,
                (uint64_t)atomic_load(&spare_resets));
    }
    for (size_t i = 0; i < HOOK_COUNT; ++i) {
        const Hook *h = &hooks[i];
        if (!h->original || h->before) continue;
        uint64_t waits = atomic_load(&h->waits);
        fprintf(stderr, "Context lock: %s: %" PRIu64 " calls, %" PRIu64 " waits (%.1f ms in all), %" PRIu64 " timeouts\n",
                h->name, (uint64_t)atomic_load(&h->calls), waits, (double)atomic_load(&h->wait_ns) / 1e6,
                (uint64_t)atomic_load(&h->timeouts));
    }
}

void runtime_install_context_lock(unsigned char *image, uint64_t image_size) {
    const char *env = getenv("BB_CONTEXT_LOCK");
    const int lock_off = env && env[0] == '0';
    g_image = image;
    const char *cmd_env = getenv("BB_CMD_FILE");
    if (cmd_env && cmd_env[0] && strlen(cmd_env) < sizeof(cmd_path) - 8) {
        snprintf(cmd_path, sizeof(cmd_path), "%s", cmd_env);
        snprintf(cmd_ack_path, sizeof(cmd_ack_path), "%s.ack", cmd_env);
        const char *dry = getenv("BB_CMD_DRYRUN");
        cmd_dryrun = dry && dry[0] == '1';
        cmd_enabled = 1;
        printf("Command channel: %s%s (polled from the pad read)\n", cmd_path,
               cmd_dryrun ? ", DRY RUN" : "");
        speed_hook_install(image, image_size);
    }
    if (lock_off) printf("Context lock: off (BB_CONTEXT_LOCK=0)\n");
    env = getenv("BB_FRAME_POOL");
    const int pool_off = env && env[0] == '0';
    /* BB_MOVIE_LOCK=0: leave the main thread's frame (0x28fe7c0) unlocked (A/B, fallback). */
    env = getenv("BB_MOVIE_LOCK");
    const int movie_off = env && env[0] == '0';
    if (movie_off && !lock_off) printf("Context lock: main thread's frame not hooked (BB_MOVIE_LOCK=0)\n");
    env = getenv("BB_FRAME_POOL_TEST");
    if (env && !pool_off) {
        pool_test_limit = strtoull(env, NULL, 10) << 10;
        printf("Frame pool: test mode, frame heap allocations past %" PRIu64 " KiB go to the spare pool\n",
               pool_test_limit >> 10);
    }
    for (size_t i = 0; i < HOOK_COUNT; ++i) {
        Hook *h = &hooks[i];
        if (h->before ? pool_off : lock_off) continue;
        if (h->offset == 0x28fe7c0 && movie_off) continue;
        if (h->offset == 0x132e5a0 && !(getenv("BB_EVENT_FILE") && getenv("BB_EVENT_FILE")[0])) continue;
        const char *what = h->before ? "Frame pool" : "Context lock";
        if (h->offset + 14 > image_size || h->offset + h->prologue_size > image_size ||
            memcmp(image + h->offset, h->prologue, h->prologue_size)) {
            printf("%s: %s at 0x%" PRIx64 " does not match Bloodborne 1.09; not hooked\n", what, h->name,
                   h->offset);
            continue;
        }
        /* Stub page (one per hook, executable): mov r11, hook; jmp common, then the moved
         * prologue and a jump back. Absolute jumps: the page can be anywhere. */
        unsigned char *page = mmap(NULL, 4096, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (page == MAP_FAILED) {
            printf("%s: no stub page for %s; not hooked\n", what, h->name);
            continue;
        }
        unsigned char *p = page;
        unsigned char *entry = p;
        *p++ = 0x49; *p++ = 0xbb; /* movabs r11, imm64 */
        uint64_t hook_address = (uint64_t)(uintptr_t)h;
        memcpy(p, &hook_address, 8);
        p += 8;
        p = put_jump(p, (uint64_t)(uintptr_t)bb_hook_common);
        p = (unsigned char *)(((uintptr_t)p + 15) & ~(uintptr_t)15);
        unsigned char *original = p;
        if (h->lea_rax_at) {
            /* lea rax,[rip+disp32] -> movabs rax, <same address> (the stub is not near the image) */
            unsigned at = h->lea_rax_at;
            int32_t disp;
            memcpy(&disp, h->prologue + at + 3, 4);
            uint64_t abs = (uint64_t)(uintptr_t)(image + h->offset + at + 7) + (uint64_t)(int64_t)disp;
            memcpy(p, h->prologue, at);
            p += at;
            *p++ = 0x48; *p++ = 0xb8;
            memcpy(p, &abs, 8);
            p += 8;
            memcpy(p, h->prologue + at + 7, h->prologue_size - at - 7);
            p += h->prologue_size - at - 7;
        } else {
            memcpy(p, h->prologue, h->prologue_size);
            p += h->prologue_size;
        }
        p = put_jump(p, (uint64_t)(uintptr_t)(image + h->offset + h->prologue_size));
        if (mprotect(page, 4096, PROT_READ | PROT_EXEC)) {
            printf("%s: stub page for %s not executable; not hooked\n", what, h->name);
            munmap(page, 4096);
            continue;
        }
        h->original = original;
        unsigned char *target = image + h->offset;
        put_jump(target, (uint64_t)(uintptr_t)entry);
        for (unsigned b = 14; b < h->prologue_size; ++b) target[b] = 0xcc; /* never reached */
        printf("%s: %s (0x%" PRIx64 ") hooked\n", what, h->name, h->offset);
    }
    atexit(print_stats);
}

void runtime_context_lock_stats(void) { print_stats(); }

/* Diagnostics for gnmdriver's context check: the hook holding the context lock when that is
 * another thread, else NULL. Read without the mutex (a snapshot for a log line). */
const char *runtime_context_lock_other(void) {
    if (!__atomic_load_n(&lock_held, __ATOMIC_RELAXED)) return NULL;
    pthread_t holder = __atomic_load_n(&lock_holder, __ATOMIC_RELAXED);
    if (pthread_equal(holder, pthread_self())) return NULL;
    const Hook *hook = __atomic_load_n(&lock_holder_hook, __ATOMIC_RELAXED);
    return hook ? hook->name : "?";
}

#else

void runtime_install_context_lock(unsigned char *image, uint64_t image_size) {
    (void)image;
    (void)image_size;
}
void runtime_context_lock_stats(void) {}
void runtime_cmd_poll(void) {}
const char *runtime_context_lock_other(void) { return NULL; }
const char *runtime_patch_conflict(uint64_t offset, const unsigned char *data, size_t size) {
    (void)offset; (void)data; (void)size; return NULL;
}

#endif
