# Peak GPU memory and time of batched 3x3 torch.linalg.eigh: whole, chunked, CPU.
# Needs only torch and a CUDA GPU. Usage: python eigh_bench.py [--full]
# --full adds smaller chunk sizes and a CPU timing.
import sys, time, torch
print(f"torch {torch.__version__} cuda {torch.version.cuda}", flush=True)
def run(a, chunk=None):
    torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats(); base = torch.cuda.memory_allocated()
    t = time.time()
    try:
        if chunk is None:
            w, v = torch.linalg.eigh(a, UPLO='U')
        else:
            out = [torch.linalg.eigh(c, UPLO='U') for c in a.split(chunk)]
            w, v = torch.cat([o[0] for o in out]), torch.cat([o[1] for o in out])
        torch.cuda.synchronize()
        return f"peak +{(torch.cuda.max_memory_allocated() - base) / 2**20:7.0f} MiB {time.time() - t:6.2f}s", w
    except RuntimeError as e:
        m = str(e)
        return ("OOM " + m.split("Tried to allocate ")[1].split(".")[0] + " GiB" if "out of memory" in m else "ERR " + m[:60].replace("\n", " ")), None
torch.manual_seed(0)
full = "--full" in sys.argv
for n in (10_000, 100_000, 1_000_000):
    a = torch.rand(n, 3, 3, device='cuda'); a = a @ a.transpose(1, 2)
    r, ref = run(a)
    print(f"n={n:>9,} whole        : {r}", flush=True)
    for chunk in ((4096, 16384, 65536) if full else (65536,)):
        if n > chunk:
            r2, got = run(a, chunk)
            print(f"n={n:>9,} chunk={chunk:>6,} : {r2}", flush=True)
    if full and n == 1_000_000:
        ac = a.cpu(); t = time.time(); wc, vc = torch.linalg.eigh(ac, UPLO='U'); dt = time.time() - t
        print(f"n={n:>9,} on CPU       : {dt:6.2f}s ({torch.get_num_threads()} threads)", flush=True)
    del a, ref
