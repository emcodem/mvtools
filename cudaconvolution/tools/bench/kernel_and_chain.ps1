# GPU kernel times of CudaConvolution (integer tables vs any-ratio design) from Vulkan / CUDA timestamps, inside the
# shared GPU lock, High priority. Synthetic static source (kernel time does not depend on content).
#   pwsh -File bench_poly.ps1 [-Backend vulkan|cuda] [-Dll <CudaConvolution.dll>] [-Tag name]
param([string]$Backend = 'vulkan', [string]$Dll = 'C:\dev\mvtools\profile\build_conv\cudaconvolution\CudaConvolution.dll',
      [string]$Tag = 'base', [int]$Frames = 400, [switch]$NoProfile, [int]$Prefetch = 0)
$ErrorActionPreference = 'Stop'
. C:\dev\mvtools\profile\gpu_lock.ps1
$out = "C:\dev\mvtools\profile\cudaconv\bench\$Tag-$Backend"
New-Item -ItemType Directory -Force $out | Out-Null
$cases = [ordered]@{
  'hd_576i_any_10'   = 'ColorBars(1920, 1080, pixel_type="YUV422P10")|CudaConvolution(width=720, height=576)'
  'hd_576i_any_8'    = 'ColorBars(1920, 1080, pixel_type="YV16")|CudaConvolution(width=720, height=576)'
  'hd_540i_table_10' = 'ColorBars(1920, 1080, pixel_type="YUV422P10")|CudaConvolution(width=960, height=540)'
  'hd_540i_any_10'   = 'ColorBars(1920, 1080, pixel_type="YUV422P10")|CudaConvolution(width=960, height=540, aperture="normal")'
  'hd_720p_any_10'   = 'ColorBars(1920, 1080, pixel_type="YUV422P10")|CudaConvolution(width=1280, height=720, scan="progressive")'
  'uhd_1080i_table_10' = 'ColorBars(3840, 2160, pixel_type="YUV422P10")|CudaConvolution(width=1920, height=1080)'
  'uhd_1080i_any_10' = 'ColorBars(3840, 2160, pixel_type="YUV422P10")|CudaConvolution(width=1920, height=1080, aperture="normal")'
  'sd_1080i_up_10'   = 'ColorBars(720, 576, pixel_type="YUV422P10")|CudaConvolution(width=1920, height=1080)'
}
$env:MVTOOLS_GPU_BACKEND = $Backend
if (-not $NoProfile) { if ($Backend -eq 'vulkan') { $env:MVG_VK_PROFILE = '1' } else { $env:MVCUDA_TIMING = '1' } }
$lock = Enter-GpuLock "cudaconv bench $Tag"
try {
  foreach ($k in $cases.Keys) {
    $src, $conv = $cases[$k] -split '\|'
    $avs = Join-Path $out "$k.avs"
    "LoadPlugin(`"$Dll`")`n$src.Trim(0, -1).Loop($Frames).AssumeFPS(50)`n$conv$(if ($Prefetch) { "`nPrefetch($Prefetch)" })" | Set-Content $avs
    $psi = [Diagnostics.ProcessStartInfo]::new('ffmpeg')
    foreach ($a in '-hide_banner', '-nostdin', '-loglevel', 'error', '-i', $avs, '-f', 'null', '-') { $psi.ArgumentList.Add($a) }
    $psi.UseShellExecute = $false; $psi.CreateNoWindow = $true
    $psi.RedirectStandardOutput = $true; $psi.RedirectStandardError = $true
    $sw = [Diagnostics.Stopwatch]::StartNew()
    $p = [Diagnostics.Process]::Start($psi)
    try { $p.PriorityClass = 'High' } catch {}
    $o = $p.StandardOutput.ReadToEndAsync(); $e = $p.StandardError.ReadToEndAsync()
    if (-not $p.WaitForExit(300000)) { $p.Kill($true); "$k TIMEOUT"; continue }
    $sw.Stop()
    ($o.Result + $e.Result) | Set-Content (Join-Path $out "$k.log")
    "{0,-20} exit {1} wall {2,6:N2} s  {3,7:N1} out fps" -f $k, $p.ExitCode, $sw.Elapsed.TotalSeconds, ($Frames / $(if ($conv -match 'progressive') { 1 } else { 2 }) / $sw.Elapsed.TotalSeconds)
  }
} finally { Exit-GpuLock $lock }
