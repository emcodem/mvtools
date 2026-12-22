<#
.SYNOPSIS
  Builds every plugin of this repo with CMake + Ninja + MSVC (x64, Release, static CRT) and collects the DLLs in one folder.

.DESCRIPTION
  Output (-Out, default <repo>\build\win-x64\bin): mvtools2.dll, DePan.dll, DePanEstimate.dll, mvtools_vsbridge.dll,
  cudafilters.dll, splatfps.dll, CudaConvolution.dll, mvtools_gpu.dll (the GPU library, Vulkan, every vendor),
  mvtools_nvhw.dll (NVIDIA hardware engines, no CUDA toolkit needed). With -CudaReference also mvtools_cuda.dll, the CUDA
  reference library for developers (needs a CUDA 12 toolkit and the MSVC 14.4x toolset; MVTOOLS_GPU_BACKEND=cuda loads it).

  Tools are taken from the parameters, else from the environment, else from the usual install locations:
    MSVC     newest Visual Studio / Build Tools with the C++ workload (vswhere); vcvars64.bat is run here. The toolset is
             MSVC 14.4x (v143; -VcvarsVer, default: the newest 14.4x installed) for every build: CUDA 12 does not accept
             the VS 2026 STL (14.5x), and 14.52 miscompiled plugin code. VS 2026: install the component
             "MSVC v143 - VS 2022 C++ x64/x86 build tools".
    CMake / Ninja  the copies inside Visual Studio, else the PATH
    NASM     -Nasm, %NASMPATH%, the PATH, Visual Studio's VC folder, %ProgramFiles%\NASM
    nvcc     CUDA 12.8 .. 12.x only (12.9 recommended; CUDA 13 has no Pascal / Volta targets): -Nvcc, %CUDA_PATH_V12_9%,
             %CUDA_PATH_V12_8%, the newest 12.x under "NVIDIA GPU Computing Toolkit", %CUDA_PATH%, the PATH;
             only used with -CudaReference
    slangc   the GPU kernels are compiled from Slang at build time (nothing of Slang is needed at run time):
             %SLANG_DIR%\bin, the PATH, else CMake downloads the pinned release into the build folder
             (cmake/MvtoolsSlang.cmake; -CMakeArgs -DMVTOOLS_SLANG_DOWNLOAD=OFF disables, -DSLANGC_EXECUTABLE=... sets it)

.EXAMPLE
  .\build_windows.ps1
  .\build_windows.ps1 -CudaReference -BuildDir C:\tmp\b -CudaArch 120-real   # + mvtools_cuda for the local RTX 50xx only
  .\build_windows.ps1 -CudaReference -CudaArchSet full   # mvtools_cuda with machine code for every architecture
                                                # (default nightly: one per GPU generation, ~30 % less build time)
  .\build_windows.ps1 -CudaReference -CudaArch 61-virtual   # Pascal code only, JIT-compiled for the local GPU
  .\build_windows.ps1 -Fresh                     # wipe the build folder first (-Clean is the old name of it)
  .\build_windows.ps1 -CudaReference -CudaArchSet full -Target mvtools_cuda   # only these CMake targets (their DLLs are
                                                # copied to -Out); split builds: one PC builds mvtools_cuda, another
                                                # the rest without -CudaReference (-VcvarsVer 14.44 = the CUDA toolset)

  The build folder is reused: only changed sources rebuild. It holds build_stamp.txt (source tree, arguments, versions
  of cl / MSVC toolset, nvcc, slangc, CMake, Ninja, NASM), written after a successful build. When the stamp is missing
  or differs, the folder's contents are wiped and the build starts fresh; one output line says which:
  "build folder: incremental" or "build folder: fresh (<reason>)". -Fresh wipes anyway (after a toolchain update in
  place that keeps every version string, or a folder that keeps failing). A -BuildDir that is a drive root, holds the
  source tree, contains .git, or is not empty without being a build folder is never wiped (the script stops).
#>
[CmdletBinding()]
param(
  [string]$BuildDir = (Join-Path $PSScriptRoot 'build\win-x64'),
  [string]$Out = '',
  [ValidateSet('Release', 'RelWithDebInfo', 'Debug')][string]$Config = 'Release',
  [string]$Nasm = '',
  [string]$Nvcc = '',
  [string]$CudaArch = '',
  [ValidateSet('nightly', 'full')][string]$CudaArchSet = 'nightly',
  [string]$VcvarsVer = '',
  # also build the CUDA reference library mvtools_cuda (developer builds; not part of releases)
  [switch]$CudaReference,
  [switch]$NoCuda, # no effect: the default build has no CUDA library any more (kept so that old command lines work)
  [switch]$NoVapourSynth,
  [Alias('Clean')][switch]$Fresh,
  [string[]]$Target = @(),
  [string[]]$CMakeArgs = @()
)
$ErrorActionPreference = 'Stop'

function Find-First([string[]]$candidates) {
  foreach ($c in $candidates) { if ($c -and (Test-Path -LiteralPath $c)) { return (Resolve-Path -LiteralPath $c).Path } }
  return $null
}
function Find-OnPath([string]$name) {
  $cmd = Get-Command $name -ErrorAction SilentlyContinue | Select-Object -First 1
  if ($cmd) { return $cmd.Source } else { return $null }
}
# CUDA release of an nvcc ("release 12.9" -> 12.9), or $null
function Get-NvccVersion([string]$nvcc) {
  if (-not $nvcc -or -not (Test-Path -LiteralPath $nvcc)) { return $null }
  $m = (& $nvcc --version 2>$null | Out-String) | Select-String 'release (\d+)\.(\d+)'
  if ($m) { return [version]"$($m.Matches[0].Groups[1].Value).$($m.Matches[0].Groups[2].Value)" } else { return $null }
}
function Test-Cuda12([version]$v) { return $v -and $v -ge [version]'12.8' -and $v.Major -eq 12 }

$vswhere = Join-Path ${env:ProgramFiles(x86)} 'Microsoft Visual Studio\Installer\vswhere.exe'
$vsPath = $null
if (Test-Path $vswhere) {
  $vsPath = & $vswhere -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath | Select-Object -First 1
}
if (-not $vsPath) { throw 'No Visual Studio / Build Tools with the C++ x64 tools found (vswhere).' }

# --- CUDA 12 (before MSVC: it decides the toolset) --------------------------------------------------------------------
$cudaArgs = @()
if (-not $CudaReference) {
  $cudaArgs += '-DMVTOOLS_CUDA=OFF'
} else {
  if ($Nvcc) {
    $v = Get-NvccVersion $Nvcc
    if (-not (Test-Cuda12 $v)) { throw "-Nvcc $Nvcc is CUDA $v; mvtools_cuda is built with CUDA 12.8 .. 12.x only (12.9 recommended)" }
  } else {
    $tk = Join-Path $env:ProgramFiles 'NVIDIA GPU Computing Toolkit\CUDA'
    $v12 = if (Test-Path $tk) {
      Get-ChildItem $tk -Directory | Where-Object { $_.Name -match '^v12\.\d+$' } |
        Sort-Object { [version]($_.Name.TrimStart('v')) } -Descending | ForEach-Object { Join-Path $_.FullName 'bin\nvcc.exe' }
    }
    $cands = @($env:CUDA_PATH_V12_9, $env:CUDA_PATH_V12_8 | Where-Object { $_ } | ForEach-Object { Join-Path $_ 'bin\nvcc.exe' }) +
      @($v12) + @($(if ($env:CUDA_PATH) { Join-Path $env:CUDA_PATH 'bin\nvcc.exe' }), (Find-OnPath 'nvcc'))
    $Nvcc = $cands | Where-Object { $_ -and (Test-Cuda12 (Get-NvccVersion $_)) } | Select-Object -First 1
  }
  if (-not $Nvcc) {
    Write-Warning 'no CUDA 12.8 .. 12.x nvcc found (install CUDA 12.9, or -Nvcc): mvtools_cuda.dll is not built'
    $cudaArgs += '-DMVTOOLS_CUDA=OFF'
  } elseif (-not $VcvarsVer) {
    # CUDA 12 needs MSVC 14.4x / 14.3x (v143): the newest one installed
    $msvc = Join-Path $vsPath 'VC\Tools\MSVC'
    $t = if (Test-Path $msvc) {
      Get-ChildItem $msvc -Directory | Where-Object { $_.Name -match '^14\.[34]\d\.' } |
        Sort-Object { [version]$_.Name } -Descending | Select-Object -First 1
    }
    if ($t) {
      $VcvarsVer = ([version]$t.Name).ToString(2)
    } else {
      $cur = Get-ChildItem $msvc -Directory -ErrorAction SilentlyContinue | Sort-Object { [version]$_.Name } -Descending | Select-Object -First 1
      if ($cur -and [version]$cur.Name -ge [version]'14.50') {
        Write-Warning (('CUDA 12 needs the MSVC 14.4x toolset (v143), only {0} is installed: mvtools_cuda.dll is not built. ' +
          'Visual Studio installer: add "MSVC v143 - VS 2022 C++ x64/x86 build tools".') -f $cur.Name)
        $Nvcc = ''
        $cudaArgs += '-DMVTOOLS_CUDA=OFF'
      }
    }
  }
  if ($Nvcc) {
    Write-Host "CUDA $(Get-NvccVersion $Nvcc): $Nvcc"
    $cudaArgs += '-DMVTOOLS_CUDA=ON'
    $cudaArgs += "-DCMAKE_CUDA_COMPILER=$($Nvcc -replace '\\','/')"
    if ($CudaArch) { $cudaArgs += "-DMVTOOLS_CUDA_ARCH=$CudaArch" }
    $cudaArgs += "-DMVTOOLS_CUDA_ARCH_SET=$CudaArchSet"
  }
}

# --- MSVC toolset: 14.4x for every build ----------------------------------------------------------------------------
# MSVC 14.52 compiled a clamp in MRecalculate's CPU path into a load through a stack value (crash / wrong vectors), so
# the plugins are built with the newest 14.4x installed (the toolset every test has run with) unless -VcvarsVer says
# otherwise.
if (-not $VcvarsVer) {
  $msvc = Join-Path $vsPath 'VC\Tools\MSVC'
  $t = if (Test-Path $msvc) {
    Get-ChildItem $msvc -Directory | Where-Object { $_.Name -match '^14\.4\d\.' } |
      Sort-Object { [version]$_.Name } -Descending | Select-Object -First 1
  }
  if ($t) {
    $VcvarsVer = ([version]$t.Name).ToString(2)
  } else {
    Write-Warning ('no MSVC 14.4x toolset installed: building with the default toolset, which is not the tested one. ' +
      'Visual Studio installer: add "MSVC v143 - VS 2022 C++ x64/x86 build tools".')
  }
}

# --- MSVC environment -----------------------------------------------------------------------------------------------
$vcvars = Join-Path $vsPath 'VC\Auxiliary\Build\vcvars64.bat'
if ($VcvarsVer -or -not $env:VCToolsInstallDir -or $env:VSCMD_ARG_TGT_ARCH -ne 'x64') {
  Write-Host "MSVC: $vcvars $(if ($VcvarsVer) { "(toolset $VcvarsVer)" })"
  $vcArgs = if ($VcvarsVer) { " -vcvars_ver=$VcvarsVer" } else { '' }
  $envDump = & cmd.exe /s /c "`"$vcvars`"$vcArgs >nul 2>&1 && set"
  if ($LASTEXITCODE -ne 0) { throw "vcvars64.bat failed" }
  foreach ($line in $envDump) {
    $i = $line.IndexOf('=')
    if ($i -gt 0) { Set-Item -Path ("env:" + $line.Substring(0, $i)) -Value $line.Substring($i + 1) }
  }
}

$vsCMake = Join-Path $vsPath 'Common7\IDE\CommonExtensions\Microsoft\CMake'
$cmake = Find-First @((Join-Path $vsCMake 'CMake\bin\cmake.exe'), (Find-OnPath 'cmake'))
$ninja = Find-First @((Join-Path $vsCMake 'Ninja\ninja.exe'), (Find-OnPath 'ninja'))
if (-not $cmake) { throw 'cmake.exe not found' }
if (-not $ninja) { throw 'ninja.exe not found' }

# --- NASM (mvtools2's assembler sources) ----------------------------------------------------------------------------
if (-not $Nasm) {
  $Nasm = Find-First @($(if ($env:NASMPATH) { Join-Path $env:NASMPATH 'nasm.exe' }), (Find-OnPath 'nasm'),
    (Join-Path $vsPath 'VC\nasm.exe'), (Join-Path $env:ProgramFiles 'NASM\nasm.exe'))
}
if (-not $Nasm) { throw 'nasm.exe not found (-Nasm or NASMPATH); mvtools2 needs it with MSVC' }

$vsArgs = @()
$vsArgs += $(if ($NoVapourSynth) { '-DMVTOOLS_VAPOURSYNTH=OFF' } else { '-DMVTOOLS_VAPOURSYNTH=ON' })
$BuildDir = [IO.Path]::GetFullPath($ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($BuildDir))
if ($BuildDir.Length -gt [IO.Path]::GetPathRoot($BuildDir).Length) { $BuildDir = $BuildDir.TrimEnd('\') }
if (-not $Out) { $Out = Join-Path $BuildDir 'bin' }

# --- build folder: incremental or fresh -----------------------------------------------------------------------------
# The folder is reused (incremental build) only when its stamp file says it was built successfully from the same source
# tree, with the same arguments and the same tools. CMake and Ninja do not follow every such change (another compiler,
# CUDA toolkit or slangc, a cache variable that a later configure keeps): a missing or differing stamp wipes the
# folder's contents first. The stamp is written after a successful build only, so an interrupted or failed first build
# is retried fresh; a failed incremental build keeps its stamp (Ninja resumes it).
function Get-ToolLine([string]$exe, [string[]]$toolArgs) {
  if (-not $exe) { return 'none' }
  $ErrorActionPreference = 'Continue'
  $o = try { & $exe @toolArgs 2>&1 | ForEach-Object { "$_".Trim() } | Where-Object { $_ } } catch { @('(no version output)') }
  return "$exe | " + (@($o) -join ' | ')
}
$slangc = if ($env:SLANG_DIR -and (Test-Path -LiteralPath (Join-Path $env:SLANG_DIR 'bin\slangc.exe'))) {
  Join-Path $env:SLANG_DIR 'bin\slangc.exe' } else { Find-OnPath 'slangc' }
$stamp = [ordered]@{
  src         = $PSScriptRoot
  builddir    = $BuildDir
  out         = $Out
  config      = $Config
  cudareference = "$([bool]$CudaReference)"
  cuda        = ($cudaArgs -join ' ')
  vapoursynth = ($vsArgs -join ' ')
  cmakeargs   = ($CMakeArgs -join ' ')
  cmake       = (Get-ToolLine $cmake @('--version') | Select-Object -First 1)
  ninja       = (Get-ToolLine $ninja @('--version'))
  nasm        = (Get-ToolLine $Nasm @('-v'))
  cl          = $(if ($cl = Find-OnPath 'cl') { "$cl | " + (& cmd.exe /d /c "`"$cl`" 2>&1" | Select-String 'Version' | Select-Object -First 1) } else { 'none' })
  msvc        = "$env:VCToolsInstallDir"
  nvcc        = $(if ($Nvcc) { Get-ToolLine $Nvcc @('--version') } else { 'none' })
  slangc      = $(if ($slangc) { Get-ToolLine $slangc @('-version') } else { 'none: the pinned release is downloaded into the build folder' })
}
$stampFile = Join-Path $BuildDir 'build_stamp.txt'
$old = [ordered]@{}
if (Test-Path -LiteralPath $stampFile) {
  foreach ($line in [IO.File]::ReadAllLines($stampFile)) {
    $i = $line.IndexOf('=')
    if ($i -gt 0 -and -not $line.StartsWith('#')) { $old[$line.Substring(0, $i)] = $line.Substring($i + 1) }
  }
}
$hasContent = (Test-Path -LiteralPath $BuildDir) -and (Get-ChildItem -LiteralPath $BuildDir -Force | Select-Object -First 1)
$reason = $null
$changed = @()
if ($Fresh) {
  $reason = '-Fresh'
} elseif (-not $hasContent) {
  $reason = 'new folder'
} elseif ($old.Count -eq 0) {
  $reason = 'no build stamp (folder of an older build script, or an interrupted / failed first build): one-time full build'
} else {
  $changed = @($stamp.Keys | Where-Object { $old[$_] -ne $stamp[$_] })
  if ($changed.Count) { $reason = "changed: $($changed -join ', ')" }
}
if ($reason) {
  Write-Host "build folder: fresh ($reason)"
  foreach ($k in $changed) { Write-Host "  $k`n    was: $($old[$k])`n    now: $($stamp[$k])" }
  if ($hasContent) {
    $src = $PSScriptRoot.TrimEnd('\')
    if ($BuildDir.TrimEnd('\') -eq [IO.Path]::GetPathRoot($BuildDir).TrimEnd('\')) { throw "refusing to wipe -BuildDir $BuildDir`: a drive root" }
    if ($src -eq $BuildDir -or $src.StartsWith($BuildDir + '\', [StringComparison]::OrdinalIgnoreCase)) {
      throw "refusing to wipe -BuildDir $BuildDir`: it holds the source tree"
    }
    if (Test-Path -LiteralPath (Join-Path $BuildDir '.git')) { throw "refusing to wipe -BuildDir $BuildDir`: it contains .git" }
    if (-not (Test-Path -LiteralPath $stampFile) -and -not (Test-Path -LiteralPath (Join-Path $BuildDir 'CMakeCache.txt'))) {
      throw "refusing to wipe -BuildDir $BuildDir`: not empty and not a build folder (no build_stamp.txt, no CMakeCache.txt)"
    }
    Get-ChildItem -LiteralPath $BuildDir -Force | Remove-Item -Recurse -Force
  }
} else {
  Write-Host 'build folder: incremental'
}
New-Item -ItemType Directory -Force $BuildDir | Out-Null

$configure = @('-G', 'Ninja', '-S', $PSScriptRoot, '-B', $BuildDir,
  "-DCMAKE_MAKE_PROGRAM=$($ninja -replace '\\','/')",
  "-DCMAKE_BUILD_TYPE=$Config",
  '-DCMAKE_C_COMPILER=cl', '-DCMAKE_CXX_COMPILER=cl',
  "-DCMAKE_ASM_NASM_COMPILER=$($Nasm -replace '\\','/')",
  "-DMVTOOLS_DIST_DIR=$($Out -replace '\\','/')",
  # the kernel lists are cache entries, so a reused folder would keep an old branch's list (missing kernel files,
  # stale split units, LNK2005); reset them to the CMakeLists defaults on every configure (same list -> same
  # build.ninja, nothing rebuilds). A -D for one of them in -CMakeArgs comes later and still wins.
  '-UMVTOOLS_VULKAN_SLANG', '-UMVTOOLS_VULKAN_PRECISE', '-UMVTOOLS_SLANG_SPLIT') + $cudaArgs + $vsArgs + $CMakeArgs

Write-Host "cmake $($configure -join ' ')"
& $cmake @configure
if ($LASTEXITCODE -ne 0) { throw "CMake configure failed ($LASTEXITCODE)" }
$sw = [Diagnostics.Stopwatch]::StartNew()
$targetArgs = @()
if ($Target.Count) { $targetArgs = @('--target') + $Target }
& $cmake --build $BuildDir --config $Config @targetArgs
if ($LASTEXITCODE -ne 0) { throw "Build failed ($LASTEXITCODE)" }
if ($Target.Count) {
  # the dist target (collects into -Out) is not part of a target build: copy the built DLLs there here
  New-Item -ItemType Directory -Force $Out | Out-Null
  foreach ($t in $Target) {
    $dll = Get-ChildItem -LiteralPath $BuildDir -Recurse -File -Filter "$t.dll" |
      Where-Object { $_.DirectoryName -ne $Out } | Sort-Object LastWriteTime -Descending | Select-Object -First 1
    if ($dll) { Copy-Item -LiteralPath $dll.FullName -Destination $Out -Force }
  }
}
if ($reason) {
  $lines = @('# build_windows.ps1: the build this folder was last built with successfully; a differing one wipes it') +
    @($stamp.Keys | ForEach-Object { "$_=$($stamp[$_])" })
  [IO.File]::WriteAllLines($stampFile, [string[]]$lines)
}
Write-Host ("Built in {0:N0} s. Plugins in {1}:" -f $sw.Elapsed.TotalSeconds, $Out)
Get-ChildItem $Out -Filter *.dll | ForEach-Object { Write-Host ("  {0,-24} {1,12:N0} bytes" -f $_.Name, $_.Length) }
