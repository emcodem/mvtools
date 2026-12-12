# CudaConvolution check on another machine (Vulkan): copy the plugin DLLs, the two test programs, AviSynth.dll and the VC++
# runtime into one folder with this script. AviSynth tests (GPU == CPU), chain speed with start-up separated.
param([string]$Device = '')
$here = $PSScriptRoot
$env:CUDACONVOLUTION_TOKEN_TEST_DIR = $here
$env:CUDACONVOLUTION_DLL = "$here\CudaConvolution.dll"
$env:MVTOOLS_GPU_BACKEND = 'vulkan'
if ($Device) { $env:MVG_VK_DEVICE = $Device }
"== avisynth vulkan"; & "$here\cudaconvolution_avs_tests.exe" 2>&1 | Select-String 'All tests|test cases|FAILED|with expansion' -Context 0,4 | Select-Object -First 12
foreach ($c in @('hd576|1920, 1080|width=720, height=576', 'hd540t|1920, 1080|width=960, height=540', 'uhd1080|3840, 2160|width=1920, height=1080')) {
  $k, $size, $args = $c -split '\|'
  foreach ($n in 2, 2, 4000) {
    $avs = Join-Path $env:TEMP "cc_box.avs"
    "LoadPlugin(`"$here\CudaConvolution.dll`")`nColorBars($size, pixel_type=`"YUV422P10`").Trim(0, -1).Loop($n).AssumeFPS(50)`nCudaConvolution($args)`nPrefetch(4)" | Set-Content $avs
    $sw = [Diagnostics.Stopwatch]::StartNew()
    $err = & ffmpeg -hide_banner -nostdin -loglevel error -i $avs -f null - 2>&1
    "  {0,-8} {1,5} in frames: {2,6:N2} s {3}" -f $k, $n, $sw.Elapsed.TotalSeconds, ($err | Select-Object -First 1)
  }
}
