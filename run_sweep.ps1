# run_sweep.ps1 — GEMM size sweep for slide 6.
# Runs bench_gemm across sizes and prints a compact GFLOPS table you can paste back.
#
# Prereq: bench_gemm is built.
#   cmake --build build --target bench_gemm --config Release
# Then:
#   ./run_sweep.ps1
#
# Sizes are multiples of 16 on purpose — the tiled kernel's edge guards were dropped, so
# non-multiples of 16 would give wrong results. (Add the guards back to sweep e.g. 1000.)
#
# Large sizes (>=8192) are for finding the L2 crossover: CPU verification auto-skips above
# 2048 (see bench_gemm.cu). Watch the naive column — when its GFLOPS starts DROPPING it has
# gone DRAM-bound, and that's where tiled should catch up / overtake.
# Memory: 8192 needs ~0.8 GB device, 16384 ~3 GB. If a size errors with a CUDA alloc failure
# you've hit your VRAM limit — remove it from the list below.

$exe = "./build/Release/bench_gemm.exe"
if (-not (Test-Path $exe)) { Write-Error "Not found: $exe  — build bench_gemm first."; exit 1 }

$sizes = 512, 1024, 2048, 4096, 8192, 16384

Write-Output ("{0,-6}  {1,12}  {2,12}  {3,8}" -f "size", "naive_GFLOPS", "tiled_GFLOPS", "speedup")
Write-Output ("-" * 44)

foreach ($n in $sizes) {
    $out = & $exe $n $n $n
    $naive = $null; $tiled = $null
    foreach ($line in $out) {
        if ($line -match 'cuda_naive\s+([\d.]+)') { $naive = [double]$matches[1] }
        if ($line -match 'cuda_tiled\s+([\d.]+)') { $tiled = [double]$matches[1] }
    }
    if ($null -ne $naive -and $null -ne $tiled -and $naive -gt 0) {
        $spd = [math]::Round($tiled / $naive, 2)
        Write-Output ("{0,-6}  {1,12:N1}  {2,12:N1}  {3,7}x" -f $n, $naive, $tiled, $spd)
    } else {
        Write-Output ("{0,-6}  (could not parse output)" -f $n)
    }
}

Write-Output ""
Write-Output "Optional profiler run (L2 hit-rate + DRAM %), needs Nsight Compute (ncu)."
Write-Output "Run the terminal as Administrator. Do NOT use --set full here (it replays every"
Write-Output "kernel launch across many passes and takes forever). Target one launch per kernel:"
$m = "lts__t_sector_hit_rate.pct,dram__throughput.avg.pct_of_peak_sustained_elapsed"
Write-Output "  ncu --metrics $m -k naive_kernel -c 1 $exe 1024 1024 1024"
Write-Output "  ncu --metrics $m -k tiled_kernel -c 1 $exe 1024 1024 1024"
